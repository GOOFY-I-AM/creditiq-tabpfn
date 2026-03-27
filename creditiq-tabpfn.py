"""
Credit Risk Scoring System — Give Me Some Credit × TabPFN
═══════════════════════════════════════════════════════════
INSTALL : pip install pyqt5 matplotlib scikit-learn numpy pandas tabpfn
DATASET : cs-training.csv  from kaggle.com/c/GiveMeSomeCredit/data

TabPFN approximates Bayesian posterior predictive:
  p(y*|x*, D) ≈ f_φ(x*, D)   [Transformer, no gradient steps at inference]
  Uncertainty → H[y*] = −Σ p̂_c · log₂(p̂_c)  [bits, 0–1 for binary]
"""

# ── stdlib ─────────────────────────────────────────────────────────────────────
import sys, os, warnings, traceback
warnings.filterwarnings("ignore")

# ── third-party ────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, brier_score_loss,
                              classification_report, confusion_matrix)

# ── PyQt5 ──────────────────────────────────────────────────────────────────────
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QTextEdit, QGroupBox, QGridLayout,
    QTableWidget, QTableWidgetItem, QHeaderView, QSplitter, QTabWidget,
    QSpinBox, QDoubleSpinBox, QProgressBar, QMessageBox, QFileDialog,
    QScrollArea, QFrame, QSizePolicy, QStackedWidget, QSlider,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize, QPropertyAnimation, QEasingCurve
from PyQt5.QtGui import QFont, QColor, QPainter, QPen, QBrush, QLinearGradient, QPixmap, QIcon

# ── matplotlib ─────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# ══════════════════════════════════════════════════════════════════════════════
#  ▌ HUGGING FACE TOKEN — paste yours here
#  ▌ Get one at: https://huggingface.co/settings/tokens
#  ▌ Leave as "" to use sklearn GradientBoosting fallback
# ══════════════════════════════════════════════════════════════════════════════
HUGGINGFACE_TOKEN: str = "YOUR_HUGGINGFACE_TOKEN"   # e.g. "hf_AbCdEfGhIjKlMnOpQrStUv"
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
#  Dataset constants
# ─────────────────────────────────────────────────────────────────────────────
GMSC_TARGET   = "SeriousDlqin2yrs"
GMSC_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

# ── Plain-English labels for non-technical staff ──────────────────────────────
FIELD_META = [
    # (display label,        hint text,                              icon, min,   max,   step,  dec,  default)
    ("Credit Card Usage %",  "How much of their credit limit they use (0–100%)",
                              "💳", 0,    100,   1,     0,   35),
    ("Age",                  "Applicant's current age in years",
                              "👤", 18,   100,   1,     0,   45),
    ("Late Payments (30–59 days)", "Number of times 30–59 days late in last 2 years",
                              "📅", 0,    15,    1,     0,    0),
    ("Debt-to-Income Ratio", "Monthly debt payments ÷ monthly income (e.g. 0.35 = 35%)",
                              "⚖️",  0,    2,     0.01,  2,   0.35),
    ("Monthly Income ($)",   "Gross monthly income in US dollars",
                              "💰", 0,    50000, 500,   0,   5000),
    ("Open Credit Accounts", "Total number of open credit lines and loans",
                              "🏦", 0,    40,    1,     0,    8),
    ("Serious Late Payments","Times 90+ days past due in last 2 years",
                              "⚠️",  0,    15,    1,     0,    0),
    ("Property Loans",       "Number of real-estate loans or lines",
                              "🏠", 0,    15,    1,     0,    1),
    ("Late Payments (60–89 days)", "Number of times 60–89 days late in last 2 years",
                              "📅", 0,    15,    1,     0,    0),
    ("Dependents",           "Number of people financially dependent on applicant",
                              "👨‍👩‍👧", 0,   10,    1,     0,    1),
]

# ─────────────────────────────────────────────────────────────────────────────
#  Design tokens — clean professional light theme (banking/fintech)
# ─────────────────────────────────────────────────────────────────────────────
BG          = "#F0F4F8"        # page background — cool grey
SURFACE     = "#FFFFFF"        # card / panel surface
SURFACE2    = "#F8FAFC"        # subtle secondary surface
BORDER      = "#CBD5E1"        # subtle border
BORDER_FOCUS= "#2563EB"        # focus ring
NAVY        = "#0F172A"        # primary text / header
BODY        = "#334155"        # body text
MUTED       = "#64748B"        # secondary / caption text
ACCENT      = "#2563EB"        # primary blue
ACCENT_LITE = "#DBEAFE"        # blue tint
ACCENT_DARK = "#1D4ED8"        # hover blue
SUCCESS     = "#059669"        # green
SUCCESS_BG  = "#D1FAE5"
WARNING     = "#D97706"        # amber
WARNING_BG  = "#FEF3C7"
DANGER      = "#DC2626"        # red
DANGER_BG   = "#FEE2E2"
REVIEW      = "#EA580C"        # orange
REVIEW_BG   = "#FFEDD5"
LOW2        = "#0891B2"        # teal for low-risk band
LOW2_BG     = "#CFFAFE"

FONT_DISPLAY = "Georgia, 'Times New Roman', serif"
FONT_BODY    = "'Segoe UI', Tahoma, Geneva, sans-serif"
FONT_MONO    = "Consolas, 'Courier New', monospace"

STYLESHEET = f"""
/* ── Base ── */
QMainWindow, QWidget {{
    background-color: {BG};
    color: {BODY};
    font-family: 'Segoe UI', Tahoma, Geneva, sans-serif;
    font-size: 13px;
}}

/* ── Cards / panels ── */
QFrame#card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QGroupBox {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    margin-top: 18px;
    padding: 14px 12px 12px 12px;
    font-weight: 600;
    font-size: 12px;
    color: {MUTED};
    letter-spacing: 0.5px;
    text-transform: uppercase;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 6px;
    background: {SURFACE};
}}

/* ── Buttons ── */
QPushButton {{
    background-color: {ACCENT};
    color: white;
    border: none;
    border-radius: 7px;
    padding: 9px 20px;
    font-weight: 600;
    font-size: 13px;
    letter-spacing: 0.2px;
}}
QPushButton:hover   {{ background-color: {ACCENT_DARK}; }}
QPushButton:pressed {{ background-color: #1e40af; }}
QPushButton:disabled {{ background-color: {BORDER}; color: {MUTED}; }}
QPushButton#secondary {{
    background-color: {SURFACE};
    color: {ACCENT};
    border: 1.5px solid {ACCENT};
}}
QPushButton#secondary:hover {{ background-color: {ACCENT_LITE}; }}
QPushButton#danger {{
    background-color: {SURFACE};
    color: {DANGER};
    border: 1.5px solid {DANGER};
}}

/* ── Inputs ── */
QLineEdit, QTextEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {SURFACE};
    color: {NAVY};
    border: 1.5px solid {BORDER};
    border-radius: 7px;
    padding: 6px 10px;
    selection-background-color: {ACCENT_LITE};
}}
QLineEdit:focus, QTextEdit:focus,
QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {BORDER_FOCUS};
    background: #F8FBFF;
}}

/* ── Sliders ── */
QSlider::groove:horizontal {{
    height: 6px;
    background: {BORDER};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    width: 18px;
    height: 18px;
    background: {ACCENT};
    border: 2px solid white;
    border-radius: 9px;
    margin: -6px 0;
    box-shadow: 0 1px 4px rgba(0,0,0,.2);
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 3px;
}}
QSlider::handle:horizontal:hover {{ background: {ACCENT_DARK}; }}

/* ── Table ── */
QTableWidget {{
    background-color: {SURFACE};
    alternate-background-color: {SURFACE2};
    color: {BODY};
    gridline-color: {BORDER};
    border: 1px solid {BORDER};
    border-radius: 8px;
    selection-background-color: {ACCENT_LITE};
    selection-color: {NAVY};
}}
QHeaderView::section {{
    background-color: {NAVY};
    color: white;
    padding: 8px 10px;
    border: none;
    font-weight: 600;
    font-size: 12px;
    letter-spacing: 0.3px;
}}
QHeaderView::section:first {{ border-top-left-radius: 8px; }}
QHeaderView::section:last  {{ border-top-right-radius: 8px; }}

/* ── Tabs ── */
QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: 10px;
    background: {SURFACE};
    top: -1px;
}}
QTabBar::tab {{
    background: {BG};
    color: {MUTED};
    padding: 9px 18px;
    border: 1px solid {BORDER};
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    margin-right: 3px;
    font-weight: 500;
}}
QTabBar::tab:selected {{
    background: {SURFACE};
    color: {ACCENT};
    font-weight: 700;
    border-bottom: 2px solid {ACCENT};
}}
QTabBar::tab:hover:!selected {{ background: {ACCENT_LITE}; color: {ACCENT}; }}

/* ── Progress ── */
QProgressBar {{
    border: 1.5px solid {BORDER};
    border-radius: 6px;
    background: {SURFACE2};
    text-align: center;
    color: {BODY};
    font-weight: 600;
    height: 14px;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 {ACCENT}, stop:1 #06b6d4);
    border-radius: 5px;
}}

/* ── Scrollbars ── */
QScrollBar:vertical {{
    background: {SURFACE2};
    width: 8px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical {{
    background: {BORDER};
    border-radius: 4px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{ background: {MUTED}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}

/* ── Splitter ── */
QSplitter::handle {{ background: {BORDER}; width: 1px; }}
"""


# ─────────────────────────────────────────────────────────────────────────────
#  TabPFN loader — version-agnostic with HF token injection
# ─────────────────────────────────────────────────────────────────────────────
def load_tabpfn(hf_token: str = ""):
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        try:
            from huggingface_hub import login
            login(token=hf_token, add_to_git_credential=False)
        except Exception:
            pass
    try:
        from tabpfn import TabPFNClassifier
        import tabpfn
        ver = getattr(tabpfn, "__version__", "?")
        os.environ["TABPFN_ALLOW_CPU_LARGE_DATASET"] = "1"
        for kwargs in [
            {"device": "cpu", "ignore_pretraining_limits": True},
            {"device": "cpu"},
            {"N_ensemble_configurations": 16, "device": "cpu"},
            {},
        ]:
            try:
                return TabPFNClassifier(**kwargs), f"TabPFN v{ver}"
            except TypeError:
                continue
        return TabPFNClassifier(), f"TabPFN v{ver}"
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier
        return (
            GradientBoostingClassifier(n_estimators=300, max_depth=5,
                                       learning_rate=0.05, subsample=0.8,
                                       random_state=42),
            "GradientBoosting  (run: pip install tabpfn)"
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Dataset loader
# ─────────────────────────────────────────────────────────────────────────────
def load_gmsc(path: str, subsample: int = 800, seed: int = 42):
    df = pd.read_csv(path, index_col=0)
    cols = GMSC_FEATURES + [GMSC_TARGET]
    df = df[cols].copy().dropna(subset=[GMSC_TARGET])
    df[GMSC_TARGET] = df[GMSC_TARGET].astype(int)
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)
    df["RevolvingUtilizationOfUnsecuredLines"] = df[
        "RevolvingUtilizationOfUnsecuredLines"].clip(0, 2)
    df["DebtRatio"]      = df["DebtRatio"].clip(0, 10)
    df["MonthlyIncome"]  = df["MonthlyIncome"].clip(0, 100_000)
    X = df[GMSC_FEATURES].values.astype(float)
    y = df[GMSC_TARGET].values.astype(int)
    n = min(subsample, 1000)
    if len(X) > n:
        _, X, _, y = train_test_split(X, y, test_size=n/len(X),
                                      stratify=y, random_state=seed)
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
#  Uncertainty + decision helpers
# ─────────────────────────────────────────────────────────────────────────────
def predictive_entropy(probs, eps=1e-12):
    p = np.clip(probs, eps, 1.0)
    return -np.sum(p * np.log2(p), axis=1)


def risk_decision(score: float, entropy: float) -> dict:
    """Returns structured decision info suitable for non-technical display."""
    if entropy > 0.70:
        return dict(tier="REVIEW",    label="Needs Review",
                    color=REVIEW,     bg=REVIEW_BG,
                    icon="🔍",
                    headline="Additional information required",
                    action="Our model is not confident enough to make a clear decision. "
                           "Please request further documentation from the applicant before proceeding.",
                    pct=int(score*100))
    if score < 0.10:
        return dict(tier="VERY_LOW",  label="Very Low Risk",
                    color=SUCCESS,    bg=SUCCESS_BG,
                    icon="✅",
                    headline="Recommended for approval",
                    action="This applicant shows excellent credit profile. "
                           "Standard loan terms apply. No additional checks required.",
                    pct=int(score*100))
    if score < 0.25:
        return dict(tier="LOW",       label="Low Risk",
                    color=LOW2,       bg=LOW2_BG,
                    icon="✔",
                    headline="Recommended for approval",
                    action="This applicant has a strong credit profile. "
                           "Approve under standard terms. Routine verification recommended.",
                    pct=int(score*100))
    if score < 0.50:
        return dict(tier="MEDIUM",    label="Medium Risk",
                    color=WARNING,    bg=WARNING_BG,
                    icon="⚠",
                    headline="Conditional approval",
                    action="This applicant carries moderate risk. Consider requesting "
                           "collateral, a co-signer, or reduced loan amount before approving.",
                    pct=int(score*100))
    return     dict(tier="HIGH",      label="High Risk",
                    color=DANGER,     bg=DANGER_BG,
                    icon="✖",
                    headline="Not recommended for approval",
                    action="This applicant has a high likelihood of default. "
                           "Decline the application or escalate to the credit committee.",
                    pct=int(score*100))


# ─────────────────────────────────────────────────────────────────────────────
#  Background worker thread
# ─────────────────────────────────────────────────────────────────────────────
class ModelWorker(QThread):
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)
    progress = pyqtSignal(int)
    log      = pyqtSignal(str)

    def __init__(self, csv_path, subsample, test_pct, seed, hf_token):
        super().__init__()
        self.csv_path = csv_path
        self.subsample = subsample
        self.test_pct  = test_pct
        self.seed = seed
        self.hf_token = hf_token

    def run(self):
        try:
            self.log.emit("Loading dataset…")
            self.progress.emit(8)
            X, y = load_gmsc(self.csv_path, self.subsample, self.seed)
            self.log.emit(f"  {len(X)} rows loaded  |  default rate: {y.mean()*100:.1f}%")
            self.progress.emit(20)

            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=self.test_pct, stratify=y,
                random_state=self.seed)
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)
            self.log.emit(f"  Train: {len(X_tr)}  |  Test: {len(X_te)}")
            self.progress.emit(30)

            self.log.emit("Loading model…")
            clf, model_name = load_tabpfn(self.hf_token)
            self.log.emit(f"  → {model_name}")
            self.progress.emit(42)

            self.log.emit("Fitting model…")
            clf.fit(X_tr, y_tr)
            self.progress.emit(58)

            self.log.emit("Running inference…")
            probs       = clf.predict_proba(X_te)
            risk_scores = probs[:, 1]
            entropy     = predictive_entropy(probs)
            preds       = (risk_scores >= 0.5).astype(int)
            self.progress.emit(72)

            auc    = roc_auc_score(y_te, risk_scores)
            brier  = brier_score_loss(y_te, risk_scores)
            report = classification_report(y_te, preds, output_dict=True)
            cm     = confusion_matrix(y_te, preds)
            self.log.emit(f"  AUC-ROC: {auc:.4f}  |  Brier: {brier:.4f}")
            self.progress.emit(84)

            self.log.emit("Computing feature importance…")
            imps = []
            for j in range(X_te.shape[1]):
                Xz = X_te.copy(); Xz[:, j] = 0.0
                imps.append(np.abs(risk_scores - clf.predict_proba(Xz)[:, 1]).mean())
            imps = np.array(imps); imps /= imps.sum() + 1e-12
            self.progress.emit(100)
            self.log.emit("Analysis complete ✔")

            self.finished.emit(dict(
                model_name=model_name, probs=probs, risk_scores=risk_scores,
                entropy=entropy, preds=preds, auc=auc, brier=brier,
                report=report, cm=cm, importances=imps,
                X_te=X_te, y_te=y_te, scaler=scaler, clf=clf,
            ))
        except Exception as e:
            self.error.emit(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")


# ─────────────────────────────────────────────────────────────────────────────
#  Custom widgets
# ─────────────────────────────────────────────────────────────────────────────

class MetricCard(QFrame):
    """Clean KPI card for the overview dashboard."""
    def __init__(self, title, value="—", subtitle="", accent=ACCENT, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumWidth(140)

        lay = QVBoxLayout(self)
        lay.setSpacing(4)
        lay.setContentsMargins(16, 14, 16, 14)

        self.title_lbl = QLabel(title.upper())
        self.title_lbl.setStyleSheet(
            f"font-size:10px;font-weight:700;color:{MUTED};"
            f"letter-spacing:0.8px;background:transparent;border:none;")

        self.val_lbl = QLabel(value)
        self.val_lbl.setStyleSheet(
            f"font-size:28px;font-weight:700;color:{accent};"
            f"font-family:Georgia,serif;background:transparent;border:none;")

        self.sub_lbl = QLabel(subtitle)
        self.sub_lbl.setStyleSheet(
            f"font-size:11px;color:{MUTED};background:transparent;border:none;")

        lay.addWidget(self.title_lbl)
        lay.addWidget(self.val_lbl)
        lay.addWidget(self.sub_lbl)

    def set_value(self, v, color=None):
        self.val_lbl.setText(str(v))
        if color:
            self.val_lbl.setStyleSheet(
                f"font-size:28px;font-weight:700;color:{color};"
                f"font-family:Georgia,serif;background:transparent;border:none;")


class SliderField(QWidget):
    """
    A labeled slider + live value display for the applicant form.
    Designed for non-technical users: shows plain-English label,
    a friendly hint, and updates the number live as the slider moves.
    """
    valueChanged = pyqtSignal(float)

    def __init__(self, icon, label, hint, mn, mx, step, decimals, default, parent=None):
        super().__init__(parent)
        self._decimals = decimals
        self._min = mn
        self._max = mx
        self._step = step

        outer = QVBoxLayout(self)
        outer.setSpacing(4)
        outer.setContentsMargins(0, 0, 0, 8)

        # top row: icon + label + value badge
        top = QHBoxLayout()
        top.setSpacing(8)

        icon_lbl = QLabel(icon)
        icon_lbl.setStyleSheet("font-size:16px;background:transparent;border:none;")
        icon_lbl.setFixedWidth(24)

        lbl = QLabel(label)
        lbl.setStyleSheet(f"font-weight:600;color:{NAVY};background:transparent;border:none;font-size:13px;")

        self.val_badge = QLabel()
        self.val_badge.setAlignment(Qt.AlignCenter)
        self.val_badge.setMinimumWidth(72)
        self.val_badge.setStyleSheet(
            f"background:{ACCENT_LITE};color:{ACCENT};font-weight:700;"
            f"border-radius:6px;padding:2px 8px;font-size:13px;border:none;")

        top.addWidget(icon_lbl)
        top.addWidget(lbl, 1)
        top.addWidget(self.val_badge)
        outer.addLayout(top)

        # hint text
        hint_lbl = QLabel(hint)
        hint_lbl.setStyleSheet(
            f"font-size:11px;color:{MUTED};padding-left:32px;"
            f"background:transparent;border:none;")
        hint_lbl.setWordWrap(True)
        outer.addWidget(hint_lbl)

        # slider
        self.slider = QSlider(Qt.Horizontal)
        n_steps = max(1, int((mx - mn) / step))
        self.slider.setRange(0, n_steps)
        self.slider.setPageStep(max(1, n_steps // 10))
        self.slider.valueChanged.connect(self._on_slide)
        outer.addWidget(self.slider)

        # min/max labels
        minmax = QHBoxLayout()
        minmax.setContentsMargins(0, 0, 0, 0)
        mn_lbl = QLabel(self._fmt(mn))
        mx_lbl = QLabel(self._fmt(mx))
        for l in (mn_lbl, mx_lbl):
            l.setStyleSheet(
                f"font-size:10px;color:{MUTED};background:transparent;border:none;")
        mx_lbl.setAlignment(Qt.AlignRight)
        minmax.addWidget(mn_lbl)
        minmax.addStretch()
        minmax.addWidget(mx_lbl)
        outer.addLayout(minmax)

        # set default
        self.set_value(default)

    def _fmt(self, v):
        if self._decimals == 0:
            return str(int(round(v)))
        return f"{v:.{self._decimals}f}"

    def _on_slide(self, idx):
        v = self._min + idx * self._step
        v = min(v, self._max)
        self.val_badge.setText(self._fmt(v))
        self.valueChanged.emit(v)

    def value(self) -> float:
        idx = self.slider.value()
        return min(self._min + idx * self._step, self._max)

    def set_value(self, v):
        idx = int(round((v - self._min) / self._step))
        idx = max(0, min(idx, self.slider.maximum()))
        self.slider.setValue(idx)
        self.val_badge.setText(self._fmt(v))


class MplCanvas(FigureCanvas):
    def __init__(self, w=6, h=4, dpi=100):
        self.fig = Figure(figsize=(w, h), dpi=dpi, facecolor=SURFACE)
        super().__init__(self.fig)
        self.setStyleSheet(f"background:{SURFACE};border:none;")

    def fresh_ax(self, title=""):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(SURFACE2)
        ax.set_title(title, color=NAVY, fontweight="bold", fontsize=11, pad=12)
        ax.tick_params(colors=BODY, labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor(BORDER); sp.set_linewidth(0.8)
        return ax

    def fresh_axes2(self):
        self.fig.clear()
        axes = self.fig.subplots(1, 2)
        for ax in axes:
            ax.set_facecolor(SURFACE2)
            ax.tick_params(colors=BODY, labelsize=9)
            for sp in ax.spines.values():
                sp.set_edgecolor(BORDER); sp.set_linewidth(0.8)
        return axes


# ─────────────────────────────────────────────────────────────────────────────
#  Result display widget for single applicant
# ─────────────────────────────────────────────────────────────────────────────
class ResultDisplay(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumHeight(180)
        self.setVisible(False)

        lay = QVBoxLayout(self)
        lay.setSpacing(10)
        lay.setContentsMargins(20, 18, 20, 18)

        # top: icon + tier label
        top = QHBoxLayout()
        self.icon_lbl   = QLabel("—")
        self.icon_lbl.setStyleSheet("font-size:32px;background:transparent;border:none;")
        self.tier_lbl   = QLabel("—")
        self.tier_lbl.setStyleSheet(
            f"font-size:20px;font-weight:700;font-family:Georgia,serif;"
            f"background:transparent;border:none;")
        top.addWidget(self.icon_lbl)
        top.addWidget(self.tier_lbl, 1)
        lay.addLayout(top)

        # headline
        self.headline = QLabel()
        self.headline.setStyleSheet(
            f"font-size:13px;font-weight:600;color:{NAVY};"
            f"background:transparent;border:none;")
        lay.addWidget(self.headline)

        # action text
        self.action_lbl = QLabel()
        self.action_lbl.setWordWrap(True)
        self.action_lbl.setStyleSheet(
            f"font-size:12px;color:{BODY};line-height:1.5;"
            f"background:transparent;border:none;")
        lay.addWidget(self.action_lbl)

        # stats row
        stats = QHBoxLayout()
        self.prob_lbl  = QLabel()
        self.conf_lbl  = QLabel()
        for l in (self.prob_lbl, self.conf_lbl):
            l.setStyleSheet(
                f"font-size:11px;color:{MUTED};background:transparent;border:none;")
        stats.addWidget(self.prob_lbl)
        stats.addStretch()
        stats.addWidget(self.conf_lbl)
        lay.addLayout(stats)

    def update(self, dec: dict, score: float, entropy: float):
        self.setVisible(True)
        self.setStyleSheet(
            f"background:{dec['bg']};border:1.5px solid {dec['color']};"
            f"border-radius:10px;")
        self.icon_lbl.setText(dec["icon"])
        self.tier_lbl.setText(dec["label"])
        self.tier_lbl.setStyleSheet(
            f"font-size:20px;font-weight:700;font-family:Georgia,serif;"
            f"color:{dec['color']};background:transparent;border:none;")
        self.headline.setText(dec["headline"])
        self.action_lbl.setText(dec["action"])
        conf = max(0, 1.0 - entropy) * 100
        self.prob_lbl.setText(f"Default probability: {score*100:.1f}%")
        self.conf_lbl.setText(f"Model confidence: {conf:.0f}%")


# ─────────────────────────────────────────────────────────────────────────────
#  Applicant Scorer panel (wizard-style, staff-friendly)
# ─────────────────────────────────────────────────────────────────────────────
class ApplicantScorer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.results = None
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        # ── header banner ─────────────────────────────────────────────────────
        banner = QFrame()
        banner.setStyleSheet(
            f"background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            f"stop:0 {ACCENT},stop:1 #0891b2);"
            f"border-radius:10px 10px 0 0;")
        banner.setFixedHeight(72)
        bl = QHBoxLayout(banner)
        bl.setContentsMargins(20, 0, 20, 0)

        b_title = QLabel("Applicant Credit Scorer")
        b_title.setStyleSheet(
            "font-size:17px;font-weight:700;color:white;"
            "font-family:Georgia,serif;background:transparent;border:none;")
        b_sub = QLabel("Enter applicant details below and click Score")
        b_sub.setStyleSheet(
            "font-size:11px;color:rgba(255,255,255,0.75);"
            "background:transparent;border:none;")

        btxt = QVBoxLayout()
        btxt.setSpacing(2)
        btxt.addWidget(b_title)
        btxt.addWidget(b_sub)
        bl.addLayout(btxt)
        bl.addStretch()

        status_dot = QLabel("● Model Ready")
        self.status_dot = status_dot
        status_dot.setStyleSheet(
            "font-size:11px;color:rgba(255,255,255,0.6);"
            "background:transparent;border:none;")
        bl.addWidget(status_dot)
        root.addWidget(banner)

        # ── scrollable form body ───────────────────────────────────────────────
        body_frame = QFrame()
        body_frame.setStyleSheet(
            f"background:{SURFACE};border:1px solid {BORDER};"
            f"border-top:none;border-radius:0 0 10px 10px;")
        body_lay = QVBoxLayout(body_frame)
        body_lay.setContentsMargins(20, 20, 20, 20)
        body_lay.setSpacing(0)

        # section label
        sec = QLabel("APPLICANT INFORMATION")
        sec.setStyleSheet(
            f"font-size:10px;font-weight:700;color:{MUTED};"
            f"letter-spacing:1px;background:transparent;border:none;"
            f"padding-bottom:12px;")
        body_lay.addWidget(sec)

        # divider
        div = QFrame(); div.setFrameShape(QFrame.HLine)
        div.setStyleSheet(f"color:{BORDER};border:none;border-top:1px solid {BORDER};")
        body_lay.addWidget(div)
        body_lay.addSpacing(12)

        # build SliderField widgets in a 2-column grid
        self.fields: list[SliderField] = []
        grid = QGridLayout()
        grid.setSpacing(12)
        grid.setHorizontalSpacing(28)

        for i, (label, hint, icon, mn, mx, step, dec, default) in enumerate(FIELD_META):
            sf = SliderField(icon, label, hint, mn, mx, step, dec, default)
            self.fields.append(sf)
            row, col = divmod(i, 2)
            grid.addWidget(sf, row, col)

        body_lay.addLayout(grid)
        body_lay.addSpacing(20)

        # divider
        div2 = QFrame(); div2.setFrameShape(QFrame.HLine)
        div2.setStyleSheet(f"color:{BORDER};border:none;border-top:1px solid {BORDER};")
        body_lay.addWidget(div2)
        body_lay.addSpacing(16)

        # action buttons row
        btn_row = QHBoxLayout()
        self.reset_btn = QPushButton("Reset to Defaults")
        self.reset_btn.setObjectName("secondary")
        self.reset_btn.setFixedWidth(160)
        self.reset_btn.clicked.connect(self._reset_fields)

        self.score_btn = QPushButton("  Score Applicant  →")
        self.score_btn.setFixedHeight(42)
        self.score_btn.setStyleSheet(
            f"background:qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            f"stop:0 {ACCENT},stop:1 #0891b2);"
            f"color:white;border:none;border-radius:8px;"
            f"font-size:14px;font-weight:700;padding:0 28px;")
        self.score_btn.clicked.connect(self._score)

        btn_row.addWidget(self.reset_btn)
        btn_row.addStretch()
        btn_row.addWidget(self.score_btn)
        body_lay.addLayout(btn_row)
        body_lay.addSpacing(16)

        # result display
        self.result_display = ResultDisplay()
        body_lay.addWidget(self.result_display)

        body_lay.addStretch()

        # wrap in scroll area
        scroll = QScrollArea()
        scroll.setWidget(body_frame)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        root.addWidget(scroll, 1)

    def set_results(self, results: dict):
        self.results = results
        self.status_dot.setText("● Model Ready")
        self.status_dot.setStyleSheet(
            f"font-size:11px;color:#86efac;"
            f"background:transparent;border:none;")

    def _reset_fields(self):
        for sf, (_, _, _, mn, mx, step, dec, default) in zip(self.fields, FIELD_META):
            sf.set_value(default)
        self.result_display.setVisible(False)

    def _score(self):
        if self.results is None:
            QMessageBox.information(
                self, "Model not ready",
                "Please load the dataset and run the analysis first.\n\n"
                "Use the 'Analysis' tab on the left side panel.")
            return

        x_raw = np.array([[f.value() for f in self.fields]])

        # re-scale Credit Card Usage from 0–100% to 0–2 range used internally
        x_raw[0, 0] = x_raw[0, 0] / 100.0
        x_raw[0, 3] = x_raw[0, 3]          # DebtRatio already in ratio form

        x_sc  = self.results["scaler"].transform(x_raw)
        probs = self.results["clf"].predict_proba(x_sc)
        score = float(probs[0, 1])
        ent   = float(predictive_entropy(probs)[0])
        dec   = risk_decision(score, ent)
        self.result_display.update(dec, score, ent)


# ─────────────────────────────────────────────────────────────────────────────
#  Setup / configuration panel (left sidebar)
# ─────────────────────────────────────────────────────────────────────────────
class SetupPanel(QWidget):
    run_requested = pyqtSignal(str, int, float, int, str)  # path,sub,test,seed,token

    def __init__(self, parent=None):
        super().__init__(parent)
        self.csv_path = ""
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setSpacing(14)
        lay.setContentsMargins(0, 0, 0, 0)

        # ── app identity block ─────────────────────────────────────────────────
        id_frame = QFrame()
        id_frame.setStyleSheet(
            f"background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f"stop:0 {NAVY},stop:1 #1e293b);"
            f"border-radius:10px;")
        id_frame.setFixedHeight(100)
        ifl = QVBoxLayout(id_frame)
        ifl.setContentsMargins(18, 14, 18, 14)
        ifl.setSpacing(4)

        title = QLabel("CreditIQ")
        title.setStyleSheet(
            "font-size:22px;font-weight:700;color:white;"
            "font-family:Georgia,serif;background:transparent;border:none;")
        sub = QLabel("Risk Scoring Platform")
        sub.setStyleSheet(
            "font-size:11px;color:rgba(255,255,255,0.55);"
            "letter-spacing:0.8px;background:transparent;border:none;")
        ifl.addWidget(title)
        ifl.addWidget(sub)
        lay.addWidget(id_frame)

        # ── dataset ───────────────────────────────────────────────────────────
        grp_ds = QGroupBox("Dataset")
        dsl = QVBoxLayout(grp_ds)
        dsl.setSpacing(8)

        note = QLabel(
            "Download <b>cs-training.csv</b> from:<br>"
            "<a href='https://www.kaggle.com/c/GiveMeSomeCredit/data' "
            "style='color:#2563EB;'>kaggle.com/c/GiveMeSomeCredit</a>")
        note.setOpenExternalLinks(True)
        note.setWordWrap(True)
        note.setStyleSheet(f"font-size:11px;color:{BODY};background:transparent;border:none;")
        dsl.addWidget(note)

        self.path_lbl = QLabel("No file selected")
        self.path_lbl.setStyleSheet(
            f"font-size:11px;color:{MUTED};font-style:italic;"
            f"background:transparent;border:none;")
        self.path_lbl.setWordWrap(True)

        browse_btn = QPushButton("📂  Browse for CSV file…")
        browse_btn.setObjectName("secondary")
        browse_btn.clicked.connect(self._browse)
        dsl.addWidget(browse_btn)
        dsl.addWidget(self.path_lbl)
        lay.addWidget(grp_ds)

        # ── HuggingFace token ─────────────────────────────────────────────────
        grp_hf = QGroupBox("HuggingFace Token  (optional)")
        hfl = QVBoxLayout(grp_hf)
        hf_note = QLabel(
            "Paste your token to use real TabPFN weights.<br>"
            "Leave blank → GradientBoosting fallback.")
        hf_note.setWordWrap(True)
        hf_note.setStyleSheet(
            f"font-size:11px;color:{MUTED};background:transparent;border:none;")
        self.hf_edit = QLineEdit()
        self.hf_edit.setPlaceholderText("hf_…")
        self.hf_edit.setEchoMode(QLineEdit.Password)
        self.hf_edit.setText(HUGGINGFACE_TOKEN)
        hfl.addWidget(hf_note)
        hfl.addWidget(self.hf_edit)
        lay.addWidget(grp_hf)

        # ── model settings ────────────────────────────────────────────────────
        grp_cfg = QGroupBox("Model Settings")
        cfg = QGridLayout(grp_cfg)
        cfg.setSpacing(8)

        def _row(label, widget, r):
            l = QLabel(label)
            l.setStyleSheet(f"font-size:12px;color:{BODY};background:transparent;border:none;")
            cfg.addWidget(l, r, 0)
            cfg.addWidget(widget, r, 1)

        self.sub_spin = QSpinBox()
        self.sub_spin.setRange(200, 1000); self.sub_spin.setValue(800)
        self.sub_spin.setSingleStep(50)
        self.sub_spin.setToolTip("Max 1000 on CPU. Increase for GPU.")
        _row("Training samples:", self.sub_spin, 0)

        self.test_spin = QSpinBox()
        self.test_spin.setRange(10, 40); self.test_spin.setValue(20)
        self.test_spin.setSuffix(" %")
        _row("Test split:", self.test_spin, 1)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 9999); self.seed_spin.setValue(42)
        _row("Random seed:", self.seed_spin, 2)

        lay.addWidget(grp_cfg)

        # ── run button + progress ─────────────────────────────────────────────
        self.run_btn = QPushButton("▶   Run Analysis")
        self.run_btn.setFixedHeight(44)
        self.run_btn.setStyleSheet(
            f"background:qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            f"stop:0 {ACCENT},stop:1 #0891b2);"
            f"color:white;border:none;border-radius:8px;"
            f"font-size:14px;font-weight:700;")
        self.run_btn.clicked.connect(self._run)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.progress.setFixedHeight(8)
        self.progress.setTextVisible(False)

        lay.addWidget(self.run_btn)
        lay.addWidget(self.progress)

        # ── log ───────────────────────────────────────────────────────────────
        grp_log = QGroupBox("Activity Log")
        lgl = QVBoxLayout(grp_log)
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setFont(QFont("Consolas", 10))
        self.log_box.setMaximumHeight(160)
        self.log_box.setStyleSheet(
            f"background:{SURFACE2};color:{BODY};border:1px solid {BORDER};"
            f"border-radius:6px;font-size:11px;")
        lgl.addWidget(self.log_box)
        lay.addWidget(grp_log)

        lay.addStretch()

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open cs-training.csv", "",
            "CSV files (*.csv);;All files (*)")
        if path:
            self.csv_path = path
            short = os.path.basename(path)
            self.path_lbl.setText(f"✔  {short}")
            self.path_lbl.setStyleSheet(
                f"font-size:11px;color:{SUCCESS};font-weight:600;"
                f"background:transparent;border:none;")
            self.log(f"File selected: {short}")

    def _run(self):
        if not self.csv_path:
            QMessageBox.warning(self, "No file",
                "Please select cs-training.csv first."); return
        self.run_btn.setEnabled(False)
        self.progress.setValue(0)
        self.run_requested.emit(
            self.csv_path,
            self.sub_spin.value(),
            self.test_spin.value() / 100.0,
            self.seed_spin.value(),
            self.hf_edit.text().strip(),
        )

    def log(self, msg: str):
        self.log_box.append(msg)
        self.log_box.verticalScrollBar().setValue(
            self.log_box.verticalScrollBar().maximum())

    def set_progress(self, v):
        self.progress.setValue(v)

    def on_done(self):
        self.run_btn.setEnabled(True)


# ─────────────────────────────────────────────────────────────────────────────
#  Analytics dashboard (right panel tabs)
# ─────────────────────────────────────────────────────────────────────────────
class AnalyticsDashboard(QTabWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build()

    def _build(self):
        # ── Overview ──────────────────────────────────────────────────────────
        self.overview_tab = QWidget()
        ov = QVBoxLayout(self.overview_tab)
        ov.setSpacing(12)
        ov.setContentsMargins(16, 16, 16, 16)

        kpi_row = QHBoxLayout(); kpi_row.setSpacing(10)
        self.kpi = {}
        kpi_defs = [
            ("AUC-ROC",       "—", "Higher is better (max 1.0)", ACCENT),
            ("Brier Score",   "—", "Lower is better (min 0.0)",  ACCENT),
            ("Precision",     "—", "Default class",              SUCCESS),
            ("Recall",        "—", "Default class",              SUCCESS),
            ("F1 Score",      "—", "Default class",              LOW2),
            ("Flagged",       "—", "Need manual review",         REVIEW),
        ]
        for title, val, sub, color in kpi_defs:
            card = MetricCard(title, val, sub, color)
            self.kpi[title] = card
            kpi_row.addWidget(card)
        ov.addLayout(kpi_row)

        self.model_badge = QLabel("Model: —")
        self.model_badge.setStyleSheet(
            f"font-size:11px;color:{MUTED};background:transparent;border:none;")
        ov.addWidget(self.model_badge)

        charts = QHBoxLayout(); charts.setSpacing(12)
        self.roc_cv = MplCanvas(5, 3.8)
        self.cal_cv = MplCanvas(5, 3.8)
        for cv in (self.roc_cv, self.cal_cv):
            cv.setStyleSheet(
                f"border:1px solid {BORDER};border-radius:8px;background:{SURFACE};")
        charts.addWidget(self.roc_cv)
        charts.addWidget(self.cal_cv)
        ov.addLayout(charts)
        self.addTab(self.overview_tab, "📊  Overview")

        # ── Risk Distribution ─────────────────────────────────────────────────
        dw = QWidget(); dl = QVBoxLayout(dw)
        dl.setContentsMargins(16, 16, 16, 16)
        self.dist_cv = MplCanvas(10, 4.5)
        self.dist_cv.setStyleSheet(
            f"border:1px solid {BORDER};border-radius:8px;background:{SURFACE};")
        dl.addWidget(self.dist_cv)
        self.addTab(dw, "📈  Risk Distribution")

        # ── Uncertainty ───────────────────────────────────────────────────────
        uw = QWidget(); ul = QVBoxLayout(uw)
        ul.setContentsMargins(16, 16, 16, 16)
        self.unc_cv = MplCanvas(10, 4.5)
        self.unc_cv.setStyleSheet(
            f"border:1px solid {BORDER};border-radius:8px;background:{SURFACE};")
        ul.addWidget(self.unc_cv)
        self.addTab(uw, "🎲  Uncertainty")

        # ── Feature Importance ────────────────────────────────────────────────
        fw = QWidget(); fl = QVBoxLayout(fw)
        fl.setContentsMargins(16, 16, 16, 16)
        self.fi_cv = MplCanvas(10, 4.5)
        self.fi_cv.setStyleSheet(
            f"border:1px solid {BORDER};border-radius:8px;background:{SURFACE};")
        fl.addWidget(self.fi_cv)
        self.addTab(fw, "🔍  Feature Importance")

        # ── Confusion Matrix ──────────────────────────────────────────────────
        cmw = QWidget(); cml = QVBoxLayout(cmw)
        cml.setContentsMargins(16, 16, 16, 16)
        self.cm_cv = MplCanvas(6, 4.5)
        self.cm_cv.setStyleSheet(
            f"border:1px solid {BORDER};border-radius:8px;background:{SURFACE};")
        cml.addWidget(self.cm_cv)
        self.addTab(cmw, "🔢  Confusion Matrix")

        # ── Results Table ─────────────────────────────────────────────────────
        tw = QWidget(); tl = QVBoxLayout(tw)
        tl.setContentsMargins(16, 16, 16, 16)
        self.rtbl = QTableWidget()
        self.rtbl.setAlternatingRowColors(True)
        self.rtbl.setSelectionBehavior(QTableWidget.SelectRows)
        tl.addWidget(self.rtbl)
        self.addTab(tw, "📋  Results Table")

        # ── Scorer ────────────────────────────────────────────────────────────
        self.scorer = ApplicantScorer()
        self.addTab(self.scorer, "👤  Score Applicant")

    # ── populate all views from results dict ──────────────────────────────────
    def populate(self, res: dict):
        self._update_kpis(res)
        self._plot_roc(res)
        self._plot_calibration(res)
        self._plot_distribution(res)
        self._plot_uncertainty(res)
        self._plot_feature_importance(res)
        self._plot_confusion(res)
        self._populate_table(res)
        self.scorer.set_results(res)
        self.model_badge.setText(f"Model: {res['model_name']}")

    def _update_kpis(self, res):
        r = res["report"]
        k = "1" if "1" in r else 1
        d = r.get(k, {})
        rev_pct = f"{(res['entropy'] > 0.70).mean()*100:.1f}%"
        self.kpi["AUC-ROC"].set_value(f"{res['auc']:.4f}")
        self.kpi["Brier Score"].set_value(f"{res['brier']:.4f}")
        self.kpi["Precision"].set_value(f"{d.get('precision',0):.3f}", SUCCESS)
        self.kpi["Recall"].set_value(f"{d.get('recall',0):.3f}", SUCCESS)
        self.kpi["F1 Score"].set_value(f"{d.get('f1-score',0):.3f}", LOW2)
        self.kpi["Flagged"].set_value(rev_pct, REVIEW)

    def _mpl_style(self, ax, xlabel="", ylabel="", legend=True):
        ax.set_xlabel(xlabel, color=BODY, fontsize=10)
        ax.set_ylabel(ylabel, color=BODY, fontsize=10)
        if legend:
            ax.legend(facecolor=SURFACE, edgecolor=BORDER,
                      labelcolor=BODY, fontsize=9,
                      framealpha=0.9)

    def _plot_roc(self, res):
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(res["y_te"], res["risk_scores"])
        ax = self.roc_cv.fresh_ax("ROC Curve")
        ax.plot(fpr, tpr, color=ACCENT, lw=2.5,
                label=f"AUC = {res['auc']:.4f}")
        ax.plot([0,1],[0,1], "--", color=BORDER, lw=1.5, label="Random")
        ax.fill_between(fpr, tpr, alpha=0.08, color=ACCENT)
        self._mpl_style(ax, "False Positive Rate", "True Positive Rate")
        self.roc_cv.fig.tight_layout(pad=1.5)
        self.roc_cv.draw()

    def _plot_calibration(self, res):
        from sklearn.calibration import calibration_curve
        frac, mean = calibration_curve(res["y_te"], res["risk_scores"], n_bins=10)
        ax = self.cal_cv.fresh_ax("Calibration Curve")
        ax.plot(mean, frac, "o-", color=WARNING, lw=2.2,
                markerfacecolor=WARNING, ms=6, label="Model")
        ax.plot([0,1],[0,1], "--", color=BORDER, lw=1.5, label="Perfect")
        ax.fill_between(mean, frac, mean, alpha=0.08, color=WARNING)
        self._mpl_style(ax, "Mean Predicted P(default)",
                        "Fraction of True Defaults")
        self.cal_cv.fig.tight_layout(pad=1.5)
        self.cal_cv.draw()

    def _plot_distribution(self, res):
        ax = self.dist_cv.fresh_ax("Risk Score Distribution by True Label")
        s, y = res["risk_scores"], res["y_te"]
        ax.hist(s[y==0], bins=50, alpha=0.7, color=SUCCESS,
                label="No Default", density=True, edgecolor="none")
        ax.hist(s[y==1], bins=50, alpha=0.7, color=DANGER,
                label="Default", density=True, edgecolor="none")
        for thr, ls, lbl in [
            (0.10, "--", "Very Low / Low"),
            (0.25, "-.", "Low / Medium"),
            (0.50, ":",  "Medium / High"),
        ]:
            ax.axvline(thr, color=MUTED, ls=ls, lw=1.2, alpha=0.8, label=lbl)
        self._mpl_style(ax, "Predicted Default Probability", "Density")
        self.dist_cv.fig.tight_layout(pad=1.5)
        self.dist_cv.draw()

    def _plot_uncertainty(self, res):
        axes = self.unc_cv.fresh_axes2()
        e, s, y = res["entropy"], res["risk_scores"], res["y_te"]

        ax = axes[0]
        ax.set_title("Risk Score vs Model Uncertainty",
                     color=NAVY, fontweight="bold", fontsize=11)
        colors = np.where(y==1, DANGER, SUCCESS)
        ax.scatter(s, e, c=colors, alpha=0.4, s=16, edgecolors="none")
        ax.axhline(0.70, color=REVIEW, ls="--", lw=1.5,
                   label="Review threshold (H=0.70)")
        ax.set_xlabel("Risk Score", color=BODY, fontsize=10)
        ax.set_ylabel("Predictive Entropy (bits)", color=BODY, fontsize=10)
        patches = [mpatches.Patch(color=SUCCESS, label="No Default"),
                   mpatches.Patch(color=DANGER,  label="Default")]
        ax.legend(handles=patches, facecolor=SURFACE,
                  edgecolor=BORDER, labelcolor=BODY, fontsize=9)

        ax2 = axes[1]
        ax2.set_title("Uncertainty Distribution",
                      color=NAVY, fontweight="bold", fontsize=11)
        ax2.hist(e, bins=40, color=ACCENT, alpha=0.75,
                 edgecolor="none", density=True)
        ax2.axvline(e.mean(), color=NAVY, ls="--", lw=1.5,
                    label=f"Mean = {e.mean():.3f}")
        ax2.axvline(0.70, color=REVIEW, ls=":", lw=1.5,
                    label="Review threshold")
        ax2.set_xlabel("Entropy (bits)", color=BODY, fontsize=10)
        ax2.set_ylabel("Density",        color=BODY, fontsize=10)
        ax2.legend(facecolor=SURFACE, edgecolor=BORDER,
                   labelcolor=BODY, fontsize=9,
                   title=f"{(e>0.70).mean()*100:.1f}% flagged",
                   title_fontsize=9)

        self.unc_cv.fig.tight_layout(pad=1.5)
        self.unc_cv.draw()

    def _plot_feature_importance(self, res):
        ax = self.fi_cv.fresh_ax("Feature Importance  (Permutation Method)")
        imp = res["importances"]
        names = [m[0] for m in FIELD_META]          # human-readable names
        idx = np.argsort(imp)
        palette = plt.cm.Blues(np.linspace(0.35, 0.85, len(imp)))
        bars = ax.barh(np.array(names)[idx], imp[idx],
                       color=palette[idx], edgecolor="none", height=0.6)
        # value labels on bars
        for bar, val in zip(bars, imp[idx]):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center", ha="left",
                    fontsize=9, color=BODY)
        ax.set_xlabel("Normalised Importance", color=BODY, fontsize=10)
        ax.set_xlim(0, imp.max() * 1.18)
        self.fi_cv.fig.tight_layout(pad=1.5)
        self.fi_cv.draw()

    def _plot_confusion(self, res):
        cm = res["cm"]
        ax = self.cm_cv.fresh_ax()
        im = ax.imshow(cm, cmap="Blues", vmin=0)
        ticks = [0, 1]; labels = ["No Default", "Default"]
        ax.set_xticks(ticks); ax.set_xticklabels(labels, color=BODY, fontsize=10)
        ax.set_yticks(ticks); ax.set_yticklabels(labels, color=BODY, fontsize=10,
                                                  rotation=90, va="center")
        ax.set_xlabel("Predicted Label", color=BODY, fontsize=10)
        ax.set_ylabel("Actual Label",    color=BODY, fontsize=10)
        ax.set_title("Confusion Matrix", color=NAVY, fontweight="bold", fontsize=11)
        for i in range(2):
            for j in range(2):
                txt_color = "white" if cm[i,j] > cm.max() * 0.6 else NAVY
                ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                        color=txt_color, fontsize=18, fontweight="700")
        self.cm_cv.fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
        self.cm_cv.fig.tight_layout(pad=1.5)
        self.cm_cv.draw()

    def _populate_table(self, res):
        s = res["risk_scores"]; e = res["entropy"]
        p = res["preds"];       t = res["y_te"]
        cols = ["#", "Default Probability", "Model Confidence",
                "Decision", "Actual Outcome", "Correct?"]
        self.rtbl.setColumnCount(len(cols))
        self.rtbl.setHorizontalHeaderLabels(cols)
        self.rtbl.setRowCount(len(s))
        for i, (sc, en, pr, tr) in enumerate(zip(s, e, p, t)):
            dec = risk_decision(sc, en)
            conf = f"{max(0, 1 - en)*100:.0f}%"
            actual = "Defaulted" if tr == 1 else "No Default"
            correct = "✔" if pr == tr else "✘"
            vals = [str(i+1), f"{sc*100:.1f}%", conf,
                    dec["label"], actual, correct]
            bg_clr = QColor(dec["bg"])
            for j, v in enumerate(vals):
                cell = QTableWidgetItem(v)
                cell.setTextAlignment(Qt.AlignCenter)
                if j == 3:
                    cell.setForeground(QColor(dec["color"]))
                    cell.setBackground(bg_clr)
                if j == 5:
                    cell.setForeground(
                        QColor(SUCCESS if pr==tr else DANGER))
                self.rtbl.setItem(i, j, cell)
        self.rtbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.rtbl.setAlternatingRowColors(True)


# ─────────────────────────────────────────────────────────────────────────────
#  Main window
# ─────────────────────────────────────────────────────────────────────────────
class CreditIQApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.worker = None
        self.setWindowTitle("CreditIQ — Risk Scoring Platform")
        self.setMinimumSize(1480, 860)
        self.setStyleSheet(STYLESHEET)
        self._build_ui()

    def _build_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        # ── Top navigation bar ────────────────────────────────────────────────
        navbar = QFrame()
        navbar.setFixedHeight(52)
        navbar.setStyleSheet(
            f"background:{NAVY};border:none;")
        nl = QHBoxLayout(navbar)
        nl.setContentsMargins(20, 0, 20, 0)

        brand = QLabel("CreditIQ")
        brand.setStyleSheet(
            "font-size:17px;font-weight:700;color:white;"
            "font-family:Georgia,serif;background:transparent;border:none;")

        nav_items = ["Dashboard", "Applicant Scorer", "Model Analytics"]
        nl.addWidget(brand)
        nl.addSpacing(30)
        for item in nav_items:
            lbl = QLabel(item)
            lbl.setStyleSheet(
                "font-size:12px;color:rgba(255,255,255,0.55);"
                "background:transparent;border:none;padding:0 12px;")
            nl.addWidget(lbl)
        nl.addStretch()

        ver_lbl = QLabel("TabPFN · Bayesian Credit Risk")
        ver_lbl.setStyleSheet(
            "font-size:10px;color:rgba(255,255,255,0.35);"
            "background:transparent;border:none;letter-spacing:0.5px;")
        nl.addWidget(ver_lbl)
        root.addWidget(navbar)

        # ── Content area ──────────────────────────────────────────────────────
        content = QWidget()
        content.setStyleSheet(f"background:{BG};")
        cl = QHBoxLayout(content)
        cl.setContentsMargins(16, 16, 16, 16)
        cl.setSpacing(16)

        # left sidebar
        self.setup = SetupPanel()
        self.setup.setFixedWidth(310)
        self.setup.run_requested.connect(self._run_analysis)

        # right dashboard
        self.dash = AnalyticsDashboard()

        cl.addWidget(self.setup)
        cl.addWidget(self.dash, 1)
        root.addWidget(content, 1)

        # ── Status bar ────────────────────────────────────────────────────────
        sb = self.statusBar()
        sb.setStyleSheet(
            f"background:{SURFACE};color:{MUTED};"
            f"border-top:1px solid {BORDER};font-size:11px;")
        sb.showMessage(
            "  Step 1: Select cs-training.csv     "
            "Step 2: Click Run Analysis     "
            "Step 3: Use the 'Score Applicant' tab to evaluate individuals")

    def _run_analysis(self, csv_path, subsample, test_pct, seed, hf_token):
        self.setup.log("─" * 44)
        self.worker = ModelWorker(csv_path, subsample, test_pct, seed, hf_token)
        self.worker.finished.connect(self._on_done)
        self.worker.error.connect(self._on_error)
        self.worker.progress.connect(self.setup.set_progress)
        self.worker.log.connect(self.setup.log)
        self.worker.start()

    def _on_done(self, res):
        self.setup.on_done()
        self.dash.populate(res)
        self.statusBar().showMessage(
            f"  Analysis complete  ·  "
            f"AUC-ROC: {res['auc']:.4f}  ·  "
            f"Model: {res['model_name']}  ·  "
            f"Switch to 'Score Applicant' tab to evaluate individual applications")

    def _on_error(self, msg):
        self.setup.on_done()
        self.setup.log(f"ERROR: {msg[:200]}")
        QMessageBox.critical(self, "Analysis Error", msg[:600])


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = CreditIQApp()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
