from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtWidgets import QMainWindow
import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import Startwindow.UI_CreateNewProject as UI_CreateNewProject
import Startwindow.UI_loadProject as UI_loadProject
import help_information.UI_copyright as UI_copyright
import Startwindow.batch_process.UI_batch as UI_batch
import os

# ---------------------------------------------------------------------------
# Helper function for cross-platform picture paths
# ---------------------------------------------------------------------------
from util.resource_path import pic_path as _pic_path
from util.i18n import SettingsDialog


# ---------------------------------------------------------------------------
# Helper widget: painted icon square used inside each card
# ---------------------------------------------------------------------------

class _IconWidget(QtWidgets.QWidget):
    """Rounded-square icon painted with QPainter."""

    def __init__(self, icon_type: str, parent=None):
        super().__init__(parent)
        self.icon_type = icon_type
        self.highlighted = False  # 初始状态为未高亮

    def set_highlighted(self, highlighted: bool):
        """设置是否高亮显示"""
        self.highlighted = highlighted
        self.update()  # 触发重绘

    def paintEvent(self, _event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        cx, cy = w / 2.0, h / 2.0

        # ── background rounded square ──────────────────────────────────────
        # 根据 highlighted 状态决定背景颜色
        bg = QtGui.QColor("#19c5ab") if self.highlighted else QtGui.QColor("#252b3b")
        bg_path = QtGui.QPainterPath()
        bg_path.addRoundedRect(QtCore.QRectF(0, 0, w, h), 18, 18)
        p.fillPath(bg_path, bg)

        # ── icon strokes ───────────────────────────────────────────────────
        pen = QtGui.QPen(
            QtGui.QColor("white"), 2.8,
            QtCore.Qt.PenStyle.SolidLine,
            QtCore.Qt.PenCapStyle.RoundCap,
            QtCore.Qt.PenJoinStyle.RoundJoin,
        )
        p.setPen(pen)

        if self.icon_type == "plus":
            p.drawLine(QtCore.QLineF(cx, cy - 14, cx, cy + 14))
            p.drawLine(QtCore.QLineF(cx - 14, cy, cx + 14, cy))

        elif self.icon_type == "folder":
            # folder body
            p.drawRoundedRect(QtCore.QRectF(cx - 15, cy - 5, 30, 18), 2.5, 2.5)
            # folder tab (top-left bump)
            p.drawRoundedRect(QtCore.QRectF(cx - 15, cy - 12, 13, 9), 2.5, 2.5)

        elif self.icon_type == "batch":
            # clipboard body
            p.drawRoundedRect(QtCore.QRectF(cx - 13, cy - 12, 26, 25), 3, 3)
            # clip at top-centre
            p.drawRoundedRect(QtCore.QRectF(cx - 5, cy - 17, 10, 8), 2, 2)
            # content lines (thinner)
            thin = QtGui.QPen(
                QtGui.QColor("white"), 2.0,
                QtCore.Qt.PenStyle.SolidLine,
                QtCore.Qt.PenCapStyle.RoundCap,
                QtCore.Qt.PenJoinStyle.RoundJoin,
            )
            p.setPen(thin)
            p.drawLine(QtCore.QLineF(cx - 8, cy - 1, cx + 8, cy - 1))
            p.drawLine(QtCore.QLineF(cx - 8, cy + 5, cx + 3, cy + 5))
            # checkmark (bottom-right)
            p.drawLine(QtCore.QLineF(cx + 3, cy + 9, cx + 7, cy + 14))
            p.drawLine(QtCore.QLineF(cx + 7, cy + 14, cx + 14, cy + 5))

        p.end()


# ---------------------------------------------------------------------------
# Card button: frame + icon + label, emits clicked signal
# ---------------------------------------------------------------------------

class _CardButton(QtWidgets.QFrame):
    clicked = QtCore.Signal()

    _STYLE_HIGHLIGHTED = """
        QFrame {{
            background-color: {bg};
            border: 2px solid #19c5ab;
            border-radius: 16px;
        }}
    """
    _STYLE_NORMAL = """
        QFrame {{
            background-color: {bg};
            border: 1.5px solid #e2e5ea;
            border-radius: 16px;
        }}
    """

    def __init__(self, text: str, icon_type: str, parent=None):
        super().__init__(parent)
        self.icon_type = icon_type
        self.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor))
        self.setFixedSize(240, 195)
        self._set_style(hovered=False)
        self._build(text)

    def _set_style(self, hovered: bool):
        # 所有按钮都使用统一的绿色悬停效果
        if hovered:
            # 悬停时都显示绿色样式
            bg = "#d8f5f0"
            self.setStyleSheet(self._STYLE_HIGHLIGHTED.format(bg=bg))
            # 设置图标高亮
            if hasattr(self, 'icon_widget'):
                self.icon_widget.set_highlighted(True)
        else:
            # 未悬停时显示默认样式
            bg = "#f5f6f8"
            self.setStyleSheet(self._STYLE_NORMAL.format(bg=bg))
            # 取消图标高亮
            if hasattr(self, 'icon_widget'):
                self.icon_widget.set_highlighted(False)

    def _build(self, text: str):
        vbox = QtWidgets.QVBoxLayout(self)
        vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        vbox.setContentsMargins(0, 28, 0, 24)
        vbox.setSpacing(16)

        # 创建图标部件，不再需要 highlighted 参数
        self.icon_widget = _IconWidget(self.icon_type)
        self.icon_widget.setFixedSize(82, 82)
        vbox.addWidget(self.icon_widget, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)

        lbl = QtWidgets.QLabel(text)
        lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet(
            "font-size: 11pt; font-weight: 500; color: #2c3e50;"
            "border: none; background: transparent;"
        )
        vbox.addWidget(lbl, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)

    # ── interaction ────────────────────────────────────────────────────────
    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def enterEvent(self, event):
        self._set_style(hovered=True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._set_style(hovered=False)
        super().leaveEvent(event)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class Ui_MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setupUi(self)

    # ── UI construction ────────────────────────────────────────────────────

    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(960, 640)
        MainWindow.setMinimumSize(780, 520)

        # window icon
        MainWindow.setWindowIcon(QtGui.QIcon(_pic_path("新图标_256.png")))

        # centre on screen
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        MainWindow.move(
            (screen.width() - 960) // 2,
            (screen.height() - 640) // 2,
        )

        # global window background
        MainWindow.setStyleSheet("QMainWindow { background-color: #ffffff; }")

        # ── central widget ─────────────────────────────────────────────────
        root = QtWidgets.QWidget()
        root.setStyleSheet("background-color: #ffffff;")
        MainWindow.setCentralWidget(root)

        root_vbox = QtWidgets.QVBoxLayout(root)
        root_vbox.setContentsMargins(0, 0, 0, 0)
        root_vbox.setSpacing(0)

        # ── thin teal accent bar at the very top ──────────────────────────
        accent = QtWidgets.QFrame()
        accent.setFixedHeight(4)
        accent.setStyleSheet(
            "background: qlineargradient("
            "x1:0, y1:0, x2:1, y2:0,"
            "stop:0 #19c5ab, stop:1 #0097e6);"
        )
        root_vbox.addWidget(accent)

        # ── main area: content ───────────────────────────────────────────
        main_hbox = QtWidgets.QHBoxLayout()
        main_hbox.setContentsMargins(0, 0, 0, 0)
        main_hbox.setSpacing(0)

        # ── content area ───────────────────────────────────────────────────
        content = QtWidgets.QWidget()
        content_vbox = QtWidgets.QVBoxLayout(content)
        content_vbox.setContentsMargins(60, 48, 60, 48)
        content_vbox.setSpacing(0)
        content_vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)

        # logo
        self.logo_label = QtWidgets.QLabel()
        self.logo_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        logo_path = _pic_path("华大智惠脑.png")
        pix = QtGui.QPixmap(logo_path)
        if not pix.isNull():
            pix = pix.scaled(
                300, 300,
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )
            self.logo_label.setPixmap(pix)
        else:
            self.logo_label.setText("🧠")
            self.logo_label.setStyleSheet("font-size: 48pt;")
        content_vbox.addWidget(self.logo_label)
        content_vbox.addSpacing(14)

        # app name
        app_name = QtWidgets.QLabel("BGI Brainiverse Studio")
        app_name.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        app_name.setStyleSheet(
            "font-size: 26pt; font-weight: bold; color: #1a1a2e; background: transparent;"
        )
        content_vbox.addWidget(app_name)
        content_vbox.addSpacing(6)

        # subtitle
        self.subtitle_label = QtWidgets.QLabel("多通道神经电生理离线分析平台  |  V2.16.4")
        self.subtitle_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.subtitle_label.setStyleSheet(
            "font-size: 10pt; color: #888888; background: transparent;"
        )
        content_vbox.addWidget(self.subtitle_label)
        content_vbox.addSpacing(40)

        # ── three card buttons ─────────────────────────────────────────────
        cards_row = QtWidgets.QHBoxLayout()
        cards_row.setSpacing(22)
        cards_row.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        self.card_new = _CardButton("创建新项目", "plus")
        self.card_new.clicked.connect(self.show_UI_CreateNewProject)

        self.card_open = _CardButton("打开已有项目", "folder")
        self.card_open.clicked.connect(self.show_loadProject)

        self.card_batch = _CardButton("批量处理", "batch")
        self.card_batch.clicked.connect(self.show_batch)

        cards_row.addWidget(self.card_new)
        cards_row.addWidget(self.card_open)
        cards_row.addWidget(self.card_batch)

        content_vbox.addLayout(cards_row)
        main_hbox.addWidget(content)

        root_vbox.addLayout(main_hbox)

        # ── status bar ───────────────────────────────────────────────────
        self.statusbar = QtWidgets.QStatusBar(parent=MainWindow)
        self.statusbar.setObjectName("statusbar")
        MainWindow.setStatusBar(self.statusbar)

        # ── top-right settings button (language switch) ──────────────────
        # 绝对定位于 central widget 右上角，不参与布局；resizeEvent 中重摆。
        self.settings_btn = QtWidgets.QPushButton("⚙", root)
        self.settings_btn.setFixedSize(40, 40)
        self.settings_btn.setToolTip("设置")
        self.settings_btn.setCursor(
            QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor))
        self.settings_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                border-radius: 20px;
                color: #6b7280;
                font-size: 15pt;
            }
            QPushButton:hover {
                background-color: #e0f7f4;
                color: #0d9486;
            }
            QPushButton:pressed {
                background-color: #c9ece5;
            }
        """)
        self.settings_btn.clicked.connect(self.show_settings_dialog)
        self._reposition_settings_btn()

        self.retranslateUi(MainWindow)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _tr = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_tr("MainWindow", "BGI Brainiverse Studio"))

    # ── slot handlers ─────────────────────────────────────────────────────

    def _center_on_parent(self, child):
        """将子窗口移动到当前窗口中心，确保在同一显示器上显示。"""
        child_geo = child.frameGeometry()
        parent_geo = self.frameGeometry()
        child_geo.moveCenter(parent_geo.center())
        child.move(child_geo.topLeft())

    # ── settings / language ───────────────────────────────────────────────

    def _reposition_settings_btn(self):
        """将设置按钮固定在窗口右上角。"""
        if hasattr(self, "settings_btn"):
            self.settings_btn.move(
                self.width() - self.settings_btn.width() - 24, 20)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reposition_settings_btn()

    def show_settings_dialog(self):
        """打开设置对话框（语言切换等）"""
        dialog = SettingsDialog(self)
        dialog.exec()

    def show_UI_CreateNewProject(self):
        self.UI_CreateNewProject = UI_CreateNewProject.Ui_CreateNewProject(start_window=self)
        self.UI_CreateNewProject.show()
        self._center_on_parent(self.UI_CreateNewProject)
        self.hide()

    def show_loadProject(self):
        self.loadProject = UI_loadProject.Ui_LoadProject(start_window=self)
        self.loadProject.show()
        self._center_on_parent(self.loadProject)
        self.hide()

    def show_batch(self):
        self.batchWindow = UI_batch.Ui_BatchWindow(start_window=self)
        self.batchWindow.show()
        self._center_on_parent(self.batchWindow)
        self.hide()

if __name__ == "__main__":
    import platform
    import os
    # 根据操作系统设置 Qt 平台插件
    if platform.system() == "Windows":
        os.environ['QT_QPA_PLATFORM'] = 'windows'
    elif platform.system() == "Darwin":
        os.environ['QT_QPA_PLATFORM'] = 'cocoa'
    else:
        os.environ['QT_QPA_PLATFORM'] = 'xcb'  # Linux 默认使用 X11
    os.environ['QT_AUTO_SCREEN_SCALE_FACTOR'] = '0'  # 禁用自动屏幕缩放

    app = QtWidgets.QApplication(sys.argv)
    ui = Ui_MainWindow()
    ui.show()
    sys.exit(app.exec())
