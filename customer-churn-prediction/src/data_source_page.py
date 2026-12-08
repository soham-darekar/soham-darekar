import hashlib
import json
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st

from src.data_connectors import (
    DataSourceError,
    data_quality_report,
    excel_sheet_names,
    fetch_rest_dataset,
    list_database_tables,
    load_database_query,
    load_database_table,
    load_uploaded_dataset,
    test_database_connection,
)
from src.data_processing import (
    FEATURE_COLUMNS,
    ID_COLUMN,
    TARGET_COLUMN,
    DatasetValidationError,
    apply_column_mapping,
    auto_map_columns,
    prepare_evaluation_data,
    prepare_prediction_data,
)
from src.session_data import (
    get_active_dataset,
    get_active_dataset_name,
    get_active_dataset_source,
    set_active_dataset,
)


_NOT_MAPPED = "— Not mapped —"


def _session_key(user_id, name):
    return f"data_source_{name}_{int(user_id)}"


def _metadata_fingerprint(frame, metadata):
    hashes = pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
    columns = repr(tuple(str(column) for column in frame.columns)).encode("utf-8")
    source = json.dumps(metadata, sort_keys=True).encode("utf-8")
    return hashlib.sha256(columns + hashes + source).hexdigest()[:16]


def _set_pending(user_id, frame, metadata):
    fingerprint = _metadata_fingerprint(frame, metadata)
    if (
        get_active_dataset_source(user_id).get("source_fingerprint")
        == fingerprint
    ):
        return
    if st.session_state.get(_session_key(user_id, "pending_fingerprint")) != fingerprint:
        st.session_state[_session_key(user_id, "pending_dataset")] = {
            "frame": frame.copy(deep=True),
            "metadata": metadata,
            "fingerprint": fingerprint,
        }
        st.session_state[_session_key(user_id, "pending_fingerprint")] = fingerprint


def _clear_pending(user_id):
    for name in ("pending_dataset", "pending_fingerprint"):
        key = _session_key(user_id, name)
        if key in st.session_state:
            del st.session_state[key]


def _render_quality_report(frame, metadata):
    quality = data_quality_report(frame)
    status = metadata.get("connection_status", "Previewed")
    columns = st.columns(5)
    columns[0].metric("Source type", metadata.get("source_type", "Unknown"))
    columns[1].metric("Records", f"{quality['rows']:,}")
    columns[2].metric("Columns", quality["columns"])
    columns[3].metric("Data quality", f"{quality['quality_score']:.1f}%")
    columns[4].metric("Connection status", status)

    left, right = st.columns(2)
    left.metric("Missing values", f"{quality['missing_cells']:,}")
    right.metric("Duplicate records", f"{quality['duplicate_rows']:,}")
    st.progress(
        quality["quality_score"] / 100,
        text=(
            "Quality score = mean of non-missing-cell rate and non-duplicate-row rate"
        ),
    )
    with st.expander("Data quality details", expanded=bool(quality["missing_by_column"])):
        st.caption("Column data types")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Column": column, "Data type": dtype}
                    for column, dtype in quality["column_types"].items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        if quality["missing_by_column"]:
            st.caption("Missing values by column")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Column": column, "Missing values": count}
                        for column, count in quality["missing_by_column"].items()
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("No missing values detected.")
    return quality


def _render_csv_source(user_id):
    uploaded = st.file_uploader(
        "Upload a UTF-8 CSV file",
        type=["csv"],
        key=f"multi_source_csv_{user_id}",
        help="Files are limited to 10 MB. Preview and map columns before activation.",
    )
    if uploaded is None:
        return
    try:
        frame = load_uploaded_dataset(uploaded.getvalue(), uploaded.name)
        _set_pending(
            user_id,
            frame,
            {
                "source_type": "CSV",
                "display_name": uploaded.name,
                "connection_status": "File read",
            },
        )
        st.success("CSV parsed successfully. Review the preview and mapping below.")
    except DataSourceError as exc:
        _clear_pending(user_id)
        st.error(str(exc))


def _render_excel_source(user_id):
    uploaded = st.file_uploader(
        "Upload an Excel workbook",
        type=["xlsx"],
        key=f"multi_source_excel_{user_id}",
        help="Only .xlsx workbooks are supported. Files are limited to 10 MB.",
    )
    if uploaded is None:
        return
    try:
        sheets = excel_sheet_names(uploaded.getvalue(), uploaded.name)
        sheet = st.selectbox(
            "Worksheet",
            sheets,
            key=f"multi_source_excel_sheet_{user_id}_{uploaded.name}",
        )
        frame = load_uploaded_dataset(
            uploaded.getvalue(),
            uploaded.name,
            sheet_name=sheet,
        )
        _set_pending(
            user_id,
            frame,
            {
                "source_type": "Excel",
                "display_name": uploaded.name,
                "sheet_name": sheet,
                "connection_status": "Workbook read",
            },
        )
        st.success(f"Worksheet '{sheet}' parsed successfully. Review the preview below.")
    except DataSourceError as exc:
        _clear_pending(user_id)
        st.error(str(exc))


def _render_database_tab(user_id):
    config_key = _session_key(user_id, "db_connection")
    database_names_key = _session_key(user_id, "db_names")
    table_options_key = _session_key(user_id, "db_tables")
    selected_database_key = _session_key(user_id, "db_selected_database")
    password_widget_key = f"database_password_{user_id}"
    clear_password_flag = _session_key(user_id, "clear_db_password")
    if st.session_state.pop(clear_password_flag, False):
        st.session_state[password_widget_key] = ""

    with st.form(f"database_connection_form_{user_id}"):
        first, second = st.columns(2)
        with first:
            database_type = st.selectbox(
                "Database engine",
                ["MySQL", "PostgreSQL"],
                key=f"database_type_{user_id}",
            )
            host = st.text_input("Host", key=f"database_host_{user_id}")
            username = st.text_input("Username", key=f"database_username_{user_id}")
            password = st.text_input(
                "Password",
                type="password",
                key=password_widget_key,
            )
        with second:
            default_port = 3306 if database_type == "MySQL" else 5432
            port = st.number_input(
                "Port",
                min_value=1,
                max_value=65535,
                value=default_port,
                step=1,
                key=f"database_port_{user_id}_{database_type.casefold()}",
            )
            initial_database = st.text_input(
                "Initial / maintenance database",
                value="postgres" if database_type == "PostgreSQL" else "",
                key=f"database_initial_db_{user_id}_{database_type.casefold()}",
                help="PostgreSQL uses this database to list databases. It is optional for MySQL.",
            )
        submitted = st.form_submit_button(
            "Test connection and list databases",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        connection = {
            "database_type": database_type,
            "host": host.strip(),
            "port": int(port),
            "username": username.strip(),
            "password": password,
            "initial_database": initial_database.strip(),
        }
        for key in (
            config_key,
            database_names_key,
            table_options_key,
            selected_database_key,
        ):
            st.session_state.pop(key, None)
        try:
            with st.spinner("Testing the database connection..."):
                databases = test_database_connection(connection)
            st.session_state[config_key] = connection
            st.session_state[database_names_key] = databases
            st.session_state[table_options_key] = []
            st.session_state[selected_database_key] = None
            st.success(
                f"Connected successfully. {len(databases)} database(s) are available."
            )
        except DataSourceError as exc:
            st.error(str(exc))

    connection = st.session_state.get(config_key)
    databases = st.session_state.get(database_names_key, [])
    if not connection:
        st.info("Enter credentials and test the connection to list accessible databases.")
        return

    st.success(f"{connection['database_type']} connection is active for this session.")
    if st.button("Disconnect and clear credentials", key=f"database_disconnect_{user_id}"):
        for key in (
            config_key,
            database_names_key,
            table_options_key,
            selected_database_key,
        ):
            st.session_state.pop(key, None)
        st.session_state[clear_password_flag] = True
        st.rerun()

    if not databases:
        st.warning("No accessible databases were returned for this account.")
        return

    database = st.selectbox(
        "Database",
        databases,
        key=f"database_selection_{user_id}",
    )
    if st.session_state.get(selected_database_key) != database:
        st.session_state[selected_database_key] = database
        st.session_state[table_options_key] = []

    table_options = st.session_state.get(table_options_key, [])
    if st.button("List tables", key=f"list_database_tables_{user_id}"):
        try:
            with st.spinner("Listing accessible tables..."):
                table_options = list_database_tables(connection, database)
            st.session_state[table_options_key] = table_options
            st.success(f"Found {len(table_options)} accessible table(s).")
        except DataSourceError as exc:
            st.error(str(exc))
            return

    table_labels = [
        f"{item['schema']}.{item['table']}" if item["schema"] else item["table"]
        for item in table_options
    ]
    if not table_labels:
        st.info("List tables to choose a customer dataset.")
        return

    selected_label = st.selectbox(
        "Table",
        table_labels,
        key=f"database_table_selection_{user_id}",
    )
    selected_table = table_options[table_labels.index(selected_label)]
    use_custom_query = st.checkbox(
        "Use a parameterized, read-only SELECT query",
        key=f"database_custom_query_{user_id}",
    )
    query = ""
    parameters_json = "{}"
    if use_custom_query:
        query = st.text_area(
            "SQL query",
            placeholder=(
                f"SELECT * FROM {selected_label} WHERE Contract = :contract"
            ),
            key=f"database_query_{user_id}",
            help="Only one SELECT against the selected table is allowed. Use named parameters.",
        )
        parameters_json = st.text_input(
            "Query parameters (JSON object)",
            value='{"contract": "Month-to-month"}',
            key=f"database_query_parameters_{user_id}",
            help="Parameter names must match the query's :name placeholders.",
        )

    if st.button("Load selected database data", type="primary", key=f"load_database_{user_id}"):
        try:
            with st.spinner("Loading database records..."):
                if use_custom_query:
                    frame = load_database_query(
                        connection,
                        database,
                        selected_table["schema"],
                        selected_table["table"],
                        query,
                        parameters_json,
                    )
                else:
                    frame = load_database_table(
                        connection,
                        database,
                        selected_table["schema"],
                        selected_table["table"],
                    )
            _set_pending(
                user_id,
                frame,
                {
                    "source_type": connection["database_type"],
                    "display_name": f"{database} / {selected_label}",
                    "database": database,
                    "schema": selected_table["schema"],
                    "table": selected_table["table"],
                    "connection_status": "Connected and loaded",
                },
            )
            st.success("Database records loaded. Review the data and feature mapping below.")
        except DataSourceError as exc:
            st.error(str(exc))


def _render_api_tab(user_id):
    token_key = f"rest_api_token_{user_id}"
    clear_token_flag = _session_key(user_id, "clear_api_token")
    if st.session_state.pop(clear_token_flag, False):
        st.session_state[token_key] = ""

    with st.form(f"rest_api_form_{user_id}"):
        endpoint = st.text_input(
            "HTTPS API endpoint",
            key=f"rest_api_endpoint_{user_id}",
            placeholder="https://api.example.com/customers",
            help="Public HTTPS only. Put authentication in the token field, not the URL.",
        )
        token = st.text_input(
            "Bearer token (optional)",
            type="password",
            key=token_key,
        )
        records_path = st.text_input(
            "JSON records path (optional)",
            key=f"rest_api_records_path_{user_id}",
            placeholder="data.customers",
            help="Leave blank for a JSON list or common data/records/results/items fields.",
        )
        submitted = st.form_submit_button(
            "Fetch and preview API data",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            with st.spinner("Fetching the API response..."):
                frame = fetch_rest_dataset(endpoint, token, records_path)
            parsed = urlsplit(endpoint.strip())
            _set_pending(
                user_id,
                frame,
                {
                    "source_type": "REST API",
                    "display_name": f"REST API · {parsed.hostname}",
                    "endpoint_host": parsed.hostname,
                    "connection_status": "HTTP data loaded",
                },
            )
            st.session_state[clear_token_flag] = True
            st.success("API data loaded. The bearer token was not saved to the active dataset.")
        except DataSourceError as exc:
            st.session_state[clear_token_flag] = True
            st.error(str(exc))


def _render_pending_mapping(user_id, pending):
    frame = pending["frame"]
    metadata = pending["metadata"]
    st.subheader("Review and map source columns")
    st.caption(
        f"Pending source: **{metadata['display_name']}** · "
        f"{len(frame):,} records · {len(frame.columns)} columns"
    )
    _render_quality_report(frame, metadata)
    st.dataframe(frame.head(10), hide_index=True, width="stretch")

    suggested = auto_map_columns(frame)
    mapped_required = sum(suggested.get(feature) is not None for feature in FEATURE_COLUMNS)
    st.info(
        f"Automatic mapping identified {mapped_required} of {len(FEATURE_COLUMNS)} required "
        "Telco model features. Verify each mapping; the dataset is not activated until "
        "the full model schema validates."
    )
    columns = [str(column) for column in frame.columns]
    source_fingerprint = pending["fingerprint"]
    selected_mapping = {}

    with st.form(f"feature_mapping_{user_id}_{source_fingerprint}"):
        st.markdown("**Required model features**")
        feature_columns = st.columns(3)
        for index, feature in enumerate(FEATURE_COLUMNS):
            options = [None, *columns]
            auto_source = suggested.get(feature)
            default_index = options.index(auto_source) if auto_source in columns else 0
            with feature_columns[index % len(feature_columns)]:
                selected_mapping[feature] = st.selectbox(
                    feature,
                    options,
                    index=default_index,
                    format_func=lambda value: _NOT_MAPPED if value is None else value,
                    key=f"map_{user_id}_{source_fingerprint}_{feature}",
                )

        with st.expander("Optional identifier and churn label mapping"):
            optional_columns = st.columns(2)
            for index, feature in enumerate((ID_COLUMN, TARGET_COLUMN)):
                options = [None, *columns]
                auto_source = suggested.get(feature)
                default_index = options.index(auto_source) if auto_source in columns else 0
                with optional_columns[index]:
                    selected_mapping[feature] = st.selectbox(
                        feature,
                        options,
                        index=default_index,
                        format_func=lambda value: _NOT_MAPPED if value is None else value,
                        key=f"map_{user_id}_{source_fingerprint}_{feature}",
                    )
        duplicate_policy = st.selectbox(
            "Exact duplicate records",
            ["Keep and report", "Remove before activation"],
            help=(
                "Choose whether to preserve repeated rows or remove exact duplicates "
                "before this dataset is used by the model."
            ),
        )

        activate = st.form_submit_button(
            "Validate mapping and use this dataset",
            type="primary",
            use_container_width=True,
        )

    if activate:
        try:
            mapped_frame = apply_column_mapping(frame, selected_mapping)
            original_rows = len(mapped_frame)
            removed_duplicates = 0
            if duplicate_policy == "Remove before activation":
                mapped_frame = mapped_frame.drop_duplicates().reset_index(drop=True)
                removed_duplicates = original_rows - len(mapped_frame)
            if TARGET_COLUMN in mapped_frame.columns:
                _, _, mapped_frame, warnings = prepare_evaluation_data(mapped_frame)
            else:
                _, mapped_frame, warnings = prepare_prediction_data(mapped_frame)
            set_active_dataset(
                user_id,
                mapped_frame,
                metadata["display_name"],
                source_metadata={
                    **metadata,
                    "source_fingerprint": source_fingerprint,
                },
            )
            _clear_pending(user_id)
            if duplicate_policy == "Remove before activation":
                st.info(
                    f"Removed {removed_duplicates:,} exact duplicate row(s) before activation."
                )
            st.success(
                "Dataset validated and activated. Existing prediction, SHAP, chatbot, "
                "retention, and report pages now use these normalized columns."
            )
            for warning in warnings:
                st.warning(warning)
            st.caption(
                "Missing feature values are retained for the existing scikit-learn "
                "imputation pipeline; non-numeric feature values are rejected."
            )
        except (DataSourceError, DatasetValidationError) as exc:
            st.error(f"Dataset was not activated: {exc}")


def render_data_sources_page(user):
    user_id = int(user["id"])
    st.header("Unified data sources")
    st.caption(
        "Import CSV, Excel, MySQL/PostgreSQL, or REST data. Review quality and map fields "
        "before the normalized dataset becomes available to the existing AI workflows."
    )

    active = get_active_dataset(user_id)
    if active is not None:
        st.subheader("Active dataset")
        active_metadata = get_active_dataset_source(user_id)
        st.caption(
            f"{get_active_dataset_name(user_id)} · "
            f"{active_metadata.get('source_type', 'Unknown')} · "
            f"Connection: {active_metadata.get('connection_status', 'Unknown')}"
        )
        _render_quality_report(active, active_metadata)
        st.dataframe(active.head(10), hide_index=True, width="stretch")
        if st.button("Clear active dataset", key=f"clear_active_dataset_{user_id}"):
            _clear_active_dataset(user_id)
            st.rerun()
    else:
        st.info("No active dataset yet. Choose a source below to get started.")

    selected_source = st.radio(
        "Choose a data source",
        ["CSV Upload", "Excel Upload", "MySQL / PostgreSQL", "REST API"],
        horizontal=True,
        key=f"data_source_choice_{user_id}",
    )
    if selected_source == "CSV Upload":
        _render_csv_source(user_id)
    elif selected_source == "Excel Upload":
        _render_excel_source(user_id)
    elif selected_source == "MySQL / PostgreSQL":
        _render_database_tab(user_id)
    else:
        _render_api_tab(user_id)

    pending = st.session_state.get(_session_key(user_id, "pending_dataset"))
    if pending is not None:
        _render_pending_mapping(user_id, pending)
        if st.button("Discard pending dataset", key=f"discard_pending_{user_id}"):
            _clear_pending(user_id)
            st.rerun()


def _clear_active_dataset(user_id):
    for suffix in (
        "active_dataset",
        "active_dataset_name",
        "active_dataset_fingerprint",
        "active_dataset_source",
        "active_dataset_scores",
        "ai_shap",
        "ai_report_pdf",
        "ai_chat_history",
    ):
        st.session_state.pop(f"{suffix}_{int(user_id)}", None)
