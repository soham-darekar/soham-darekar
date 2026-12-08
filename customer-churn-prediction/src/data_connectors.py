import ipaddress
import json
import socket
import zipfile
from io import BytesIO
from urllib.parse import urlsplit

import pandas as pd
import requests
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from src.config import MAX_UPLOAD_BYTES
from src.data_processing import DatasetValidationError, load_csv_upload

try:
    from sqlalchemy import MetaData, Table, URL, create_engine, inspect, select, text
    from sqlalchemy.exc import SQLAlchemyError

    _SQLALCHEMY_IMPORT_ERROR = None
except (ImportError, OSError) as exc:
    _SQLALCHEMY_IMPORT_ERROR = exc

    class SQLAlchemyError(Exception):
        pass


MAX_SOURCE_ROWS = 100_000
MAX_SOURCE_COLUMNS = 200
MAX_API_RESPONSE_BYTES = MAX_UPLOAD_BYTES
CONNECT_TIMEOUT_SECONDS = 10
API_TIMEOUT = (3, 15)


class DataSourceError(ValueError):
    """An expected connection, response, or external dataset problem."""


def _require_sqlalchemy():
    if _SQLALCHEMY_IMPORT_ERROR is not None:
        raise DataSourceError(
            "SQLAlchemy could not be loaded. Reinstall the database dependencies and "
            "check Windows Application Control policy settings."
        ) from _SQLALCHEMY_IMPORT_ERROR


def validate_source_frame(frame):
    if not isinstance(frame, pd.DataFrame):
        raise DataSourceError("The data source did not return a tabular dataset.")
    if frame.empty:
        raise DataSourceError("The data source returned no customer records.")
    if len(frame.columns) == 0:
        raise DataSourceError("The data source returned no columns.")
    if len(frame.columns) > MAX_SOURCE_COLUMNS:
        raise DataSourceError(
            f"The dataset has more than the supported {MAX_SOURCE_COLUMNS} columns."
        )
    if len(frame) > MAX_SOURCE_ROWS:
        raise DataSourceError(
            f"The dataset exceeds the {MAX_SOURCE_ROWS:,}-row processing limit."
        )
    for column in frame.columns:
        nested_values = frame[column].map(
            lambda value: isinstance(value, (dict, list, tuple, set))
        )
        if nested_values.any():
            raise DataSourceError(
                f"Column '{column}' contains nested values. Select or normalize scalar "
                "customer fields before importing."
            )

    columns = [str(column).strip() for column in frame.columns]
    if any(not column for column in columns):
        raise DataSourceError("Every source column must have a non-empty name.")
    duplicates = sorted(
        column for column in set(columns) if columns.count(column) > 1
    )
    if duplicates:
        raise DataSourceError(
            "Source column names must be unique after trimming spaces: "
            + ", ".join(duplicates[:10])
        )
    normalized = frame.copy()
    normalized.columns = columns
    return normalized


def excel_sheet_names(payload, filename, max_bytes=MAX_UPLOAD_BYTES):
    if not filename.lower().endswith(".xlsx"):
        raise DataSourceError("Upload an Excel workbook with the .xlsx extension.")
    if not payload:
        raise DataSourceError("The uploaded workbook is empty.")
    if len(payload) > max_bytes:
        raise DataSourceError(
            f"File is larger than the {max_bytes // (1024 * 1024)} MB upload limit."
        )
    try:
        with pd.ExcelFile(BytesIO(payload), engine="openpyxl") as workbook:
            sheets = list(workbook.sheet_names)
    except (ImportError, OSError, ValueError, zipfile.BadZipFile) as exc:
        raise DataSourceError(
            "The Excel workbook is corrupted or could not be opened."
        ) from exc
    if not sheets:
        raise DataSourceError("The Excel workbook contains no worksheets.")
    return sheets


def load_uploaded_dataset(payload, filename, sheet_name=None):
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix == "csv":
        try:
            return validate_source_frame(
                load_csv_upload(payload, filename, max_bytes=MAX_UPLOAD_BYTES)
            )
        except DatasetValidationError as exc:
            raise DataSourceError(str(exc)) from exc
    if suffix != "xlsx":
        raise DataSourceError("Upload a UTF-8 .csv file or an .xlsx workbook.")

    sheets = excel_sheet_names(payload, filename)
    selected_sheet = sheet_name or sheets[0]
    if selected_sheet not in sheets:
        raise DataSourceError("The selected worksheet does not exist in this workbook.")
    try:
        frame = pd.read_excel(
            BytesIO(payload),
            sheet_name=selected_sheet,
            engine="openpyxl",
        )
    except (ImportError, OSError, ValueError, zipfile.BadZipFile) as exc:
        raise DataSourceError(
            "The selected worksheet could not be read as a table."
        ) from exc
    return validate_source_frame(frame)


def data_quality_report(frame):
    frame = validate_source_frame(frame)
    rows, columns = frame.shape
    missing_cells = int(frame.isna().sum().sum())
    duplicate_rows = int(frame.duplicated().sum())
    cell_count = rows * columns
    missing_ratio = missing_cells / cell_count if cell_count else 1.0
    duplicate_ratio = duplicate_rows / rows if rows else 1.0
    quality_score = max(0.0, 100.0 * (1.0 - (missing_ratio + duplicate_ratio) / 2))
    return {
        "rows": int(rows),
        "columns": int(columns),
        "missing_cells": missing_cells,
        "duplicate_rows": duplicate_rows,
        "quality_score": round(quality_score, 1),
        "column_types": {
            str(column): str(dtype) for column, dtype in frame.dtypes.items()
        },
        "missing_by_column": {
            str(column): int(count)
            for column, count in frame.isna().sum().items()
            if count
        },
    }


def _database_driver(database_type):
    database_type = str(database_type).strip().casefold()
    if database_type == "mysql":
        return "mysql+pymysql", "mysql"
    if database_type in {"postgres", "postgresql"}:
        return "postgresql+pg8000", "postgres"
    raise DataSourceError("Choose either MySQL or PostgreSQL.")


def build_database_url(connection, database=None):
    _require_sqlalchemy()
    driver, _ = _database_driver(connection.get("database_type"))
    host = str(connection.get("host", "")).strip()
    username = str(connection.get("username", "")).strip()
    if not host or not username:
        raise DataSourceError("Enter the database host and username.")
    try:
        port = int(connection.get("port"))
    except (TypeError, ValueError) as exc:
        raise DataSourceError("Enter a valid database port.") from exc
    if port < 1 or port > 65535:
        raise DataSourceError("The database port must be between 1 and 65535.")

    return URL.create(
        drivername=driver,
        username=username,
        password=str(connection.get("password") or ""),
        host=host,
        port=port,
        database=database,
    )


def _open_database_engine(connection, database=None):
    _require_sqlalchemy()
    _, dialect = _database_driver(connection.get("database_type"))
    selected_database = database or connection.get("initial_database") or None
    connect_args = {"connect_timeout": CONNECT_TIMEOUT_SECONDS}
    try:
        engine = create_engine(
            build_database_url(connection, selected_database),
            connect_args=connect_args,
            hide_parameters=True,
            pool_pre_ping=True,
            pool_timeout=CONNECT_TIMEOUT_SECONDS,
        )
    except (SQLAlchemyError, ImportError, OSError, TypeError, ValueError) as exc:
        raise DataSourceError(
            "Could not configure the database connection. Check the connection fields."
        ) from exc
    return engine, dialect


def test_database_connection(connection):
    engine, dialect = _open_database_engine(connection)
    try:
        with engine.connect() as database_connection:
            database_connection.execute(text("SELECT 1"))
            if dialect == "mysql":
                result = database_connection.execute(text("SHOW DATABASES"))
                databases = [str(row[0]) for row in result]
            else:
                result = database_connection.execute(
                    text(
                        "SELECT datname FROM pg_database "
                        "WHERE datallowconn = :allow_connections "
                        "AND NOT datistemplate ORDER BY datname"
                    ),
                    {"allow_connections": True},
                )
                databases = [str(row[0]) for row in result]
        if not databases and connection.get("initial_database"):
            databases = [str(connection["initial_database"])]
        return sorted(set(databases), key=str.casefold)
    except (SQLAlchemyError, ImportError, OSError) as exc:
        raise DataSourceError(
            "Database connection failed. Check the host, port, account permissions, "
            "and database settings."
        ) from exc
    finally:
        engine.dispose()


def list_database_tables(connection, database):
    engine, dialect = _open_database_engine(connection, database)
    try:
        inspector = inspect(engine)
        if dialect == "mysql":
            return [
                {"schema": None, "table": table}
                for table in inspector.get_table_names()
            ]
        schemas = [
            schema
            for schema in inspector.get_schema_names()
            if schema not in {"information_schema", "pg_catalog"}
        ]
        return [
            {"schema": schema, "table": table}
            for schema in schemas
            for table in inspector.get_table_names(schema=schema)
        ]
    except (SQLAlchemyError, ImportError, OSError) as exc:
        raise DataSourceError(
            "Could not list tables. Check database permissions and the selected database."
        ) from exc
    finally:
        engine.dispose()


def _database_frame(connection, database, statement, engine=None):
    owns_engine = engine is None
    if engine is None:
        engine, _ = _open_database_engine(connection, database)
    try:
        with engine.connect() as database_connection:
            result = database_connection.execute(statement)
            rows = result.fetchmany(MAX_SOURCE_ROWS + 1)
            if len(rows) > MAX_SOURCE_ROWS:
                raise DataSourceError(
                    f"Query results exceed the {MAX_SOURCE_ROWS:,}-row limit."
                )
            frame = pd.DataFrame(rows, columns=result.keys())
        return validate_source_frame(frame)
    except DataSourceError:
        raise
    except (SQLAlchemyError, ImportError, OSError) as exc:
        raise DataSourceError(
            "The database query failed. Check the selected table, query, and permissions."
        ) from exc
    finally:
        if owns_engine:
            engine.dispose()


def load_database_table(connection, database, schema, table):
    engine, dialect = _open_database_engine(connection, database)
    try:
        inspector = inspect(engine)
        allowed = inspector.get_table_names(schema=schema if dialect == "postgres" else None)
        if table not in allowed:
            raise DataSourceError("The selected table is not available in this database.")
        table_object = Table(
            table,
            MetaData(),
            schema=schema if dialect == "postgres" else None,
            autoload_with=engine,
        )
        statement = select(table_object).limit(MAX_SOURCE_ROWS + 1)
        return _database_frame(
            connection,
            database,
            statement,
            engine=engine,
        )
    except DataSourceError:
        raise
    except SQLAlchemyError as exc:
        raise DataSourceError(
            "Could not load the selected database table. Check access permissions."
        ) from exc
    finally:
        engine.dispose()


def validate_read_only_query(query, database_type, database, schema, table, parameters):
    _, dialect = _database_driver(database_type)
    statement = str(query).strip()
    if not statement or len(statement) > 10_000:
        raise DataSourceError("Enter a custom SELECT query under 10,000 characters.")
    if any(token in statement for token in (";", "--", "/*", "*/", "#")):
        raise DataSourceError(
            "Use one SELECT statement without comments or statement separators."
        )
    try:
        parsed_statements = sqlglot.parse(statement, read=dialect)
    except ParseError as exc:
        raise DataSourceError("The custom SQL query could not be parsed.") from exc
    if len(parsed_statements) != 1 or not isinstance(parsed_statements[0], exp.Select):
        raise DataSourceError("Only one read-only SELECT query is allowed.")
    parsed = parsed_statements[0]
    if (
        parsed.find(exp.With)
        or parsed.find(exp.Subquery)
        or parsed.find(exp.Func)
        or any(parsed.args.get(key) for key in ("into", "locks", "lock"))
    ):
        raise DataSourceError(
            "Custom SQL cannot use CTEs, subqueries, database functions, locks, or INTO."
        )
    if parsed.args.get("limit") or parsed.args.get("offset"):
        raise DataSourceError(
            "Do not add LIMIT or OFFSET; results are capped automatically."
        )

    table_nodes = list(parsed.find_all(exp.Table))
    if not table_nodes:
        raise DataSourceError("The query must read from the selected database table.")
    for node in table_nodes:
        if node.name.casefold() != str(table).casefold():
            raise DataSourceError(
                "The query may reference only the table selected above."
            )
        if node.db and node.db.casefold() != str(schema or "").casefold():
            raise DataSourceError(
                "The query may reference only the selected schema and table."
            )
        if node.catalog and node.catalog.casefold() != str(database).casefold():
            raise DataSourceError(
                "The query may reference only the selected database."
            )
    if parsed.find(exp.Literal):
        raise DataSourceError(
            "Use named bind parameters (for example :contract) and provide their values "
            "as JSON. Literal values are not accepted."
        )

    placeholders = {
        str(node.this) for node in parsed.find_all(exp.Placeholder) if node.this
    }
    if not isinstance(parameters, dict):
        raise DataSourceError("Query parameters must be supplied as a JSON object.")
    if set(parameters) != placeholders:
        raise DataSourceError(
            "The JSON parameter names must exactly match the query's named bind parameters."
        )
    if any(
        not isinstance(value, (str, int, float, bool, type(None)))
        for value in parameters.values()
    ):
        raise DataSourceError("SQL bind parameter values must be simple JSON scalars.")
    return f"{statement} LIMIT {MAX_SOURCE_ROWS + 1}", parameters


def load_database_query(
    connection, database, schema, table, query, parameters_json="{}"
):
    try:
        parameters = json.loads(parameters_json or "{}")
    except json.JSONDecodeError as exc:
        raise DataSourceError("Query parameters must be valid JSON.") from exc
    statement, parameters = validate_read_only_query(
        query,
        connection.get("database_type"),
        database,
        schema,
        table,
        parameters,
    )
    from sqlalchemy import bindparam

    sqlalchemy_statement = text(statement)
    for name in parameters:
        sqlalchemy_statement = sqlalchemy_statement.bindparams(bindparam(name))
    return _database_frame(
        connection,
        database,
        sqlalchemy_statement.bindparams(**parameters),
    )


def _validate_public_https_url(url):
    value = str(url).strip()
    if len(value) > 2048:
        raise DataSourceError("The API URL is too long.")
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise DataSourceError("Enter a valid HTTPS API URL.") from exc
    if (
        parsed.scheme.casefold() != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise DataSourceError(
            "Use a public HTTPS URL without embedded credentials, query strings, or fragments."
        )
    if port is not None and (port < 1 or port > 65535):
        raise DataSourceError("The API URL contains an invalid port.")

    try:
        addresses = {ipaddress.ip_address(parsed.hostname)}
    except ValueError:
        try:
            addresses = {
                ipaddress.ip_address(item[4][0])
                for item in socket.getaddrinfo(
                    parsed.hostname, port or 443, type=socket.SOCK_STREAM
                )
            }
        except (OSError, ValueError) as exc:
            raise DataSourceError("The API hostname could not be resolved.") from exc
    if not addresses or any(not address.is_global for address in addresses):
        raise DataSourceError(
            "Private, local, and link-local API destinations are not allowed."
        )
    return value


def _records_from_json(payload, records_path):
    selected = payload
    path = str(records_path or "").strip()
    if path:
        for key in path.split("."):
            if not isinstance(selected, dict) or key not in selected:
                raise DataSourceError(
                    "The configured JSON records path does not exist in the API response."
                )
            selected = selected[key]
    elif isinstance(payload, dict):
        candidate_keys = ("data", "records", "results", "items")
        matches = [
            payload[key]
            for key in candidate_keys
            if key in payload and isinstance(payload[key], list)
        ]
        if len(matches) == 1:
            selected = matches[0]
        elif len(matches) > 1:
            raise DataSourceError(
                "The API response contains multiple possible record lists. "
                "Set the JSON records path to select one."
            )
    if isinstance(selected, dict):
        selected = [selected]
    if (
        not isinstance(selected, list)
        or not selected
        or not all(isinstance(item, dict) for item in selected)
    ):
        raise DataSourceError(
            "The API must return a non-empty JSON list of customer objects. "
            "Set the records path for nested API responses."
        )
    if len(selected) > MAX_SOURCE_ROWS:
        raise DataSourceError(
            f"The API response exceeds the {MAX_SOURCE_ROWS:,}-record limit."
        )
    return pd.json_normalize(selected, sep=".")


def fetch_rest_dataset(url, token="", records_path=""):
    safe_url = _validate_public_https_url(url)
    headers = {"Accept": "application/json"}
    if str(token).strip():
        headers["Authorization"] = f"Bearer {str(token).strip()}"

    response = None
    try:
        response = requests.get(
            safe_url,
            headers=headers,
            timeout=API_TIMEOUT,
            allow_redirects=False,
            stream=True,
        )
        if 300 <= response.status_code < 400:
            raise DataSourceError(
                "The API redirected the request. Redirects are disabled for security."
            )
        if response.status_code < 200 or response.status_code >= 300:
            raise DataSourceError(
                f"The API returned HTTP {response.status_code}. Check the endpoint and token."
            )
        content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip()
        if content_type and not (
            content_type.casefold() == "application/json"
            or content_type.casefold().endswith("+json")
        ):
            raise DataSourceError("The API response is not JSON.")
        content_length = response.headers.get("Content-Length")
        if content_length:
            try:
                declared_size = int(content_length)
            except ValueError as exc:
                raise DataSourceError("The API returned an invalid Content-Length.") from exc
            if declared_size < 0:
                raise DataSourceError("The API returned an invalid Content-Length.")
            if declared_size > MAX_API_RESPONSE_BYTES:
                raise DataSourceError(
                    "The API response exceeds the 10 MB response-size limit."
                )

        chunks = []
        total_bytes = 0
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > MAX_API_RESPONSE_BYTES:
                raise DataSourceError(
                    "The API response exceeds the 10 MB response-size limit."
                )
            chunks.append(chunk)
        try:
            payload = json.loads(b"".join(chunks))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DataSourceError("The API returned invalid JSON.") from exc
    except DataSourceError:
        raise
    except requests.Timeout as exc:
        raise DataSourceError("The API request timed out.") from exc
    except requests.RequestException as exc:
        raise DataSourceError("The API request failed. Check the endpoint and network.") from exc
    finally:
        if response is not None:
            response.close()

    return validate_source_frame(_records_from_json(payload, records_path))
