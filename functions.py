import pandas as pd
import numpy as np
from scipy.stats import skew

class DataToolbox:

    # Supported transformation types for schema configuration
    ALLOWED_TYPES = {"string", "numeric", "date", "drop"}

    def __init__(self):
        # Stores learned transformation parameters per dataset
        # Structure:
        # {
        #   dataset_name: {
        #       "maps": {col: {fwd, inv}},
        #       "scalers": {col: scaling params},
        #       "dates": {col: reference_date}
        #   }
        # }
        self.state = {}

        # Indicates whether fit() has been executed
        self.fitted = False

    # =====================================================
    # DATA CLEANING
    # =====================================================
    def _clean(self, df):
        """
        Standardize missing values across datasets.

        Replaces common string representations of null values
        with np.nan to ensure consistent downstream processing.
        """
        return df.replace(
            ["N/A", "NA", "na", "null", "None", ""],
            np.nan
        )

    # =====================================================
    # TYPE VALIDATION HELPERS
    # =====================================================
    def _is_numeric(self, s):
        """Check if a pandas Series is numeric."""
        return pd.api.types.is_numeric_dtype(s)

    def _is_string(self, s):
        """Check if a pandas Series is object/string type."""
        return s.dtype == "object"

    # =====================================================
    # FIT: LEARN TRANSFORMATIONS
    # =====================================================
    def fit(self, data_dict, config_dict):
        """
        Learn transformation parameters for each dataset and column.

        Parameters:
        - data_dict: {dataset_name: DataFrame}
        - config_dict: {dataset_name: {column: type}}

        Learns:
        - categorical mappings
        - numeric scaling parameters (with outlier handling)
        - date reference points
        """

        for name, df in data_dict.items():

            df = self._clean(df)

            # Initialize storage for this dataset
            self.state[name] = {
                "maps": {},
                "scalers": {},
                "dates": {}
            }

            config = config_dict[name]

            for col, t in config.items():

                if col not in df.columns:
                    continue

                # -------- STRING ENCODING --------
                if t == "string":
                    """
                    Create forward and inverse mappings for categorical values.
                    Enables consistent encoding and potential reverse mapping.
                    """
                    vals = sorted(df[col].dropna().unique())

                    fwd = {v: i for i, v in enumerate(vals)}
                    inv = {i: v for v, i in fwd.items()}

                    self.state[name]["maps"][col] = {
                        "fwd": fwd,
                        "inv": inv
                    }

                # -------- NUMERIC SCALING --------
                elif t == "numeric":
                    """
                    Learn scaling parameters with robustness:
                    - IQR-based outlier clipping
                    - skew detection for optional log transform
                    """
                    s = pd.to_numeric(df[col], errors="coerce").dropna()
                    if s.empty:
                        continue

                    q1, q3 = s.quantile([0.25, 0.75])
                    iqr = q3 - q1
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr

                    clipped = s.clip(lower, upper)

                    skew = clipped.skew()

                    self.state[name]["scalers"][col] = {
                        "min": clipped.min(),
                        "max": clipped.max(),
                        "lower": lower,
                        "upper": upper,
                        "skew": skew,
                        "log": abs(skew) > 1  # automatic skew handling
                    }

                # -------- DATE HANDLING --------
                elif t == "date":
                    """
                    Store reference (minimum) date for relative time encoding.
                    """
                    d = pd.to_datetime(df[col], errors="coerce")
                    self.state[name]["dates"][col] = d.min()

        self.fitted = True
        return self.state

class GeneralAnalysisEngine:

    def __init__(self):
        self.tables = {}
        self.relations = {}

    # =========================
    # TABLE MANAGEMENT
    # =========================
    def add_table(self, name, df):
        self.tables[name] = df.copy()

    def get(self, name):
        if name not in self.tables:
            raise ValueError(f"{name} not found")
        return self.tables[name].copy()

    def save(self, name, df):
        self.tables[name] = df.copy()

    # =========================
    # RELATIONS
    # =========================
    def relate(self, left, right, on, how="inner"):
        self.relations[(left, right)] = {"on": on, "how": how}

    def join(self, left, right):
        rel = self.relations.get((left, right)) or self.relations.get((right, left))
        if not rel:
            raise ValueError("No relation defined")

        return self.get(left).merge(self.get(right), on=rel["on"], how=rel["how"])

    # =========================
    # CORE OPERATIONS
    # =========================
    def query(self, df, condition):
        return df.query(condition)

    def group(self, df, by, agg):
        return df.groupby(by).agg(agg).reset_index()

    def add_col(self, df, name, func):
        df = df.copy()
        df[name] = df.apply(func, axis=1)
        return df

    def cumulative(self, df, group, col, new_col):
        df = df.copy()
        df[new_col] = df.groupby(group)[col].cumsum()
        return df

    def bucket(self, df, col, bins, labels, new_col):
        df = df.copy()
        df[new_col] = pd.cut(df[col], bins=bins, labels=labels)
        return df

    # =========================
    # ANALYSIS OPERATORS
    # =========================
    def corr(self, df, col1, col2, method="pearson"):
        return df[[col1, col2]].dropna().corr(method=method).iloc[0,1]

    def compare(self, df, group_col, value_col, agg="mean"):
        return df.groupby(group_col)[value_col].agg(agg).sort_values(ascending=False)

    def crosstab(self, df, col1, col2, normalize=None):
        return pd.crosstab(df[col1], df[col2], normalize=normalize)

    def rate(self, df, num_col, denom_col, new_col):
        df = df.copy()
        df[new_col] = df[num_col] / df[denom_col]
        return df

    # =========================
    # PIPELINE EXECUTION
    # =========================
    def run(self, steps):
        """
        steps = list of lambdas/functions
        Each step takes df and returns df
        """
        df = None
        for step in steps:
            df = step(df) if df is not None else step()
        return df


import matplotlib.pyplot as plt


class DataVizEngine:

    def __init__(self):
        # Default figure size used across all visualizations for consistency
        self.figsize = (10, 5)

    # =====================================================
    # GENERIC PLOTTING CORE
    # =====================================================
    def plot(self, x, y, kind="line", title=""):
        """
        Base plotting function for simple visualizations.

        Supports:
        - line plots (trend analysis)
        - bar charts (categorical comparison)
        - scatter plots (relationship inspection)
        """

        plt.figure(figsize=self.figsize)

        if kind == "line":
            plt.plot(x, y)

        elif kind == "bar":
            plt.bar(x, y)

        elif kind == "scatter":
            plt.scatter(x, y)

        # Standard formatting for readability across all plots
        plt.title(title)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    # =====================================================
    # CATEGORICAL COMPARISON VISUALIZATION
    # =====================================================
    def compare_plot(self, df, x, y, kind="bar", title="Comparison"):
        """
        Visualizes aggregated comparisons across categories.

        Typical use cases:
        - teams vs win rate
        - players vs runs
        - venues vs average score
        """

        # Sort ensures consistent visual ranking interpretation
        df = df.sort_values(by=y, ascending=False)

        self.plot(df[x], df[y], kind=kind, title=title)

    # =====================================================
    # DISTRIBUTION ANALYSIS
    # =====================================================
    def distribution(self, df, col, bins=20, title="Distribution"):
        """
        Displays frequency distribution of a numeric variable.

        Useful for:
        - runs distribution
        - wickets distribution
        - score spread across matches
        """

        plt.figure(figsize=self.figsize)
        plt.hist(df[col].dropna(), bins=bins)
        plt.title(title)
        plt.tight_layout()
        plt.show()

    # =====================================================
    # RELATIONSHIP ANALYSIS (CORRELATION VISUAL)
    # =====================================================
    def correlation_plot(self, df, x, y, title="Correlation"):
        """
        Visual inspection of relationship between two numeric variables.

        Helps evaluate:
        - strength of association
        - linearity vs noise
        """

        plt.figure(figsize=self.figsize)
        plt.scatter(df[x], df[y])
        plt.title(title)
        plt.xlabel(x)
        plt.ylabel(y)
        plt.tight_layout()
        plt.show()

    # =====================================================
    # TIME / TREND ANALYSIS
    # =====================================================
    def trend(self, df, x, y, title="Trend"):
        """
        Shows progression of a metric over time or ordered sequence.

        Common use cases:
        - season performance trends
        - scoring evolution
        - player consistency over time
        """

        df = df.sort_values(by=x)
        self.plot(df[x], df[y], kind="line", title=title)

    # =====================================================
    # AUTOMATED VISUALIZATION SELECTION
    # =====================================================
    def auto(self, df, x, y, title="Auto Visualization"):
        """
        Automatically selects an appropriate visualization type
        based on data types of input columns.

        Logic:
        - numeric vs numeric → scatter (relationship view)
        - categorical vs numeric → bar (comparison view)
        - fallback → categorical comparison
        """

        # Both numeric → relationship analysis
        if pd.api.types.is_numeric_dtype(df[x]) and pd.api.types.is_numeric_dtype(df[y]):
            self.correlation_plot(df, x, y, title)

        # One categorical → comparison view
        elif pd.api.types.is_numeric_dtype(df[y]):
            self.compare_plot(df, x, y, kind="bar", title=title)

        else:
            self.compare_plot(df, x, y, kind="bar", title=title)