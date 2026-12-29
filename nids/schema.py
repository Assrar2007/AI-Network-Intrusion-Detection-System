"""Declarative descriptions of the network-flow CSV layouts this app accepts.

Column naming in public flow datasets is inconsistent (spaces vs underscores,
leading spaces, mixed case). `normalise_columns` collapses those differences so
a schema can be matched without the user hand-editing their file.

Only a small *core* of columns is required per schema. The published feature
lists for these datasets are long and vary between releases/mirrors, so the app
deliberately requires only columns it can check, and treats every other numeric
column as an optional extra feature. This is a pragmatic compatibility choice,
not a claim of full conformance to any official specification.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Column-name normalisation
# --------------------------------------------------------------------------

_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def normalise_name(name: str) -> str:
    """Canonicalise a single column name: lowercase, underscore-separated."""
    return _NON_ALNUM.sub("_", str(name).strip().lower()).strip("_")


def normalise_columns(columns) -> list[str]:
    """Canonicalise an iterable of column names, preserving order."""
    return [normalise_name(c) for c in columns]


# --------------------------------------------------------------------------
# Schema definitions
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FlowSchema:
    """A supported CSV layout.

    Attributes:
        key: Stable identifier used in the UI and in exports.
        title: Human-readable name.
        description: One-line summary shown in the UI.
        label_column: Canonical name of the label column.
        required_features: Columns that must be present (canonical names).
        categorical_features: Subset of features to be treated as categorical.
        benign_labels: Canonical label values mapped to class 0 (benign).
        reference: Where the layout is documented.
    """

    key: str
    title: str
    description: str
    label_column: str
    required_features: tuple[str, ...]
    categorical_features: tuple[str, ...] = ()
    benign_labels: frozenset[str] = field(default_factory=frozenset)
    reference: str = ""
    #: Columns documented as annotations about a record rather than flow
    #: measurements (e.g. NSL-KDD's per-record "difficulty" score, derived
    #: from how many reference classifiers got the record right). They are
    #: excluded from the features because they encode label information.
    annotation_columns: tuple[str, ...] = ()

    def required_columns(self) -> tuple[str, ...]:
        return tuple(self.required_features) + (self.label_column,)


CICFLOW_SCHEMA = FlowSchema(
    key="cicflow",
    title="CIC-style flow export (CICIDS2017 / CSE-CIC-IDS2018 / CICFlowMeter)",
    description=(
        "Bidirectional flow records exported by CICFlowMeter and used by the "
        "CIC intrusion-detection datasets. Only a core subset of columns is "
        "required; any further numeric columns are used as extra features."
    ),
    label_column="label",
    required_features=(
        "destination_port",
        "flow_duration",
        "total_fwd_packets",
        "total_backward_packets",
    ),
    benign_labels=frozenset({"benign", "normal", "0", "false"}),
    reference="https://www.unb.ca/cic/datasets/ids-2017.html",
)

NSLKDD_SCHEMA = FlowSchema(
    key="nslkdd",
    title="NSL-KDD connection records",
    description=(
        "The 41-feature connection records of the NSL-KDD dataset. Files "
        "distributed without a header row can be given one on upload."
    ),
    label_column="label",
    required_features=(
        "duration",
        "protocol_type",
        "service",
        "flag",
        "src_bytes",
        "dst_bytes",
        "count",
        "srv_count",
    ),
    categorical_features=("protocol_type", "service", "flag"),
    benign_labels=frozenset({"normal", "benign", "0", "false"}),
    annotation_columns=("difficulty",),
    reference="https://www.unb.ca/cic/datasets/nsl.html",
)

GENERIC_SCHEMA = FlowSchema(
    key="generic",
    title="Generic labelled flow table",
    description=(
        "Any CSV with one row per flow, at least two numeric feature columns "
        "and a label column you choose. Use this for your own exports."
    ),
    label_column="label",
    required_features=(),
    benign_labels=frozenset({"benign", "normal", "0", "false", "no", "negative"}),
    reference="",
)

SCHEMAS: dict[str, FlowSchema] = {
    s.key: s for s in (CICFLOW_SCHEMA, NSLKDD_SCHEMA, GENERIC_SCHEMA)
}

#: Full NSL-KDD feature order, for files distributed without a header row.
NSLKDD_HEADER: tuple[str, ...] = (
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
)


#: Identifier / bookkeeping columns, by canonical name. These name a specific
#: host, connection or moment rather than describing flow behaviour, so using
#: them as features lets a model memorise *who* or *when* instead of learning
#: behaviour - classic leakage in CIC-style exports, whose files contain
#: "Flow ID", "Source IP", "Destination IP", "Source Port" and "Timestamp".
#: They are kept aside as metadata (for group- and time-aware splitting) and
#: are never fed to the model. "destination_port" is deliberately NOT listed:
#: it is a documented CIC feature describing the service contacted.
IDENTIFIER_COLUMNS: frozenset[str] = frozenset({
    "flow_id", "source_ip", "src_ip", "destination_ip", "dst_ip",
    "source_port", "src_port", "timestamp", "unnamed_0", "index", "id",
})

#: Identifier columns that are meaningful grouping keys for a group-aware split.
GROUP_CANDIDATES: tuple[str, ...] = (
    "source_ip", "src_ip", "destination_ip", "dst_ip", "flow_id",
)

#: Identifier columns that are meaningful orderings for a time-aware split.
TIME_CANDIDATES: tuple[str, ...] = ("timestamp",)


def get_schema(key: str) -> FlowSchema:
    try:
        return SCHEMAS[key]
    except KeyError:
        raise KeyError(
            f"Unknown schema {key!r}. Known schemas: {sorted(SCHEMAS)}"
        ) from None


def detect_schema(columns) -> FlowSchema:
    """Pick the most specific schema whose required columns are all present."""
    present = set(normalise_columns(columns))
    for schema in (NSLKDD_SCHEMA, CICFLOW_SCHEMA):
        if set(schema.required_columns()) <= present:
            return schema
    return GENERIC_SCHEMA


def is_benign(value, schema: FlowSchema) -> bool:
    """Map one raw label value onto the benign class."""
    return normalise_name(value) in {normalise_name(b) for b in schema.benign_labels}
