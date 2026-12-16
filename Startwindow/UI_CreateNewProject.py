from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtWidgets import QMainWindow, QFileDialog
import workline.UI_workline as workline
import os
from util import file_process
import sys
import datetime
import help_information.UI_copyright as UI_copyright
from workline.tab3_data_kilosort.run_sorting_cli import show_info, show_warning, show_error
from util.i18n import SettingsDialog, tr


# ---------------------------------------------------------------------------
# Helper function for cross-platform picture paths
# ---------------------------------------------------------------------------
from util.resource_path import pic_path as _pic_path


# ---------------------------------------------------------------------------
# Shared style helpers
# ---------------------------------------------------------------------------

def _input_style() -> str:
    return """
        QLineEdit {
            padding: 0 12px;
            border: 1.5px solid #dde1e7;
            border-radius: 8px;
            background-color: #ffffff;
            font-size: 10pt;
            color: #333333;
        }
        QLineEdit:focus { border-color: #19c5ab; }
        QLineEdit::placeholder { color: #b0b8c4; }
    """


def _browse_btn_style() -> str:
    return """
        QPushButton {
            background-color: #f5f6f8;
            color: #4a5568;
            border: 1.5px solid #dde1e7;
            border-radius: 8px;
            font-size: 10pt;
            font-weight: 500;
        }
        QPushButton:hover  { background-color: #e8eaed; }
        QPushButton:pressed { background-color: #dde1e7; }
    """


# ---------------------------------------------------------------------------
# Sidebar helpers
# ---------------------------------------------------------------------------

class _SidebarLogoWidget(QtWidgets.QWidget):
    clicked = QtCore.Signal()

    def __init__(self, img_path: str, parent=None):
        super().__init__(parent)
        self.setFixedSize(54, 54)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        pix = QtGui.QPixmap(img_path)
        self._pix = (
            pix.scaled(36, 36,
                       QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                       QtCore.Qt.TransformationMode.SmoothTransformation)
            if not pix.isNull() else None
        )

    def paintEvent(self, _event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        bg = QtGui.QPainterPath()
        bg.addRoundedRect(QtCore.QRectF(0, 0, 54, 54), 12, 12)
        p.fillPath(bg, QtGui.QColor("#19c5ab"))
        if self._pix:
            x = (54 - self._pix.width()) // 2
            y = (54 - self._pix.height()) // 2
            p.drawPixmap(x, y, self._pix)
        p.end()

    def mousePressEvent(self, event):
        self.clicked.emit()
        super().mousePressEvent(event)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class Ui_CreateNewProject(QMainWindow):

    def __init__(self, start_window=None):
        super().__init__()
        self.start_window = start_window  # 保存启动窗口引用
        self.setupUi(self)

    def _center_on_parent(self, child):
        """将子窗口移动到当前窗口中心，确保在同一显示器上显示。"""
        child_geo = child.frameGeometry()
        parent_geo = self.frameGeometry()
        child_geo.moveCenter(parent_geo.center())
        child.move(child_geo.topLeft())

    def setupUi(self, CreateNewProject):
        CreateNewProject.setObjectName("CreateNewProject")
        CreateNewProject.resize(960, 720)
        CreateNewProject.setMinimumSize(800, 580)

        CreateNewProject.setWindowIcon(QtGui.QIcon(_pic_path("新图标_256.png")))

        geo = QtWidgets.QApplication.primaryScreen().availableGeometry()
        CreateNewProject.move(
            (geo.width() - 960) // 2,
            (geo.height() - 720) // 2,
        )

        # ── root widget ────────────────────────────────────────────────────
        root = QtWidgets.QWidget()
        root_hbox = QtWidgets.QHBoxLayout(root)
        root_hbox.setContentsMargins(0, 0, 0, 0)
        root_hbox.setSpacing(0)
        CreateNewProject.setCentralWidget(root)

        # ── left dark sidebar ──────────────────────────────────────────────
        sidebar = QtWidgets.QWidget()
        sidebar.setFixedWidth(82)
        sidebar.setStyleSheet("background-color: #1a2035;")
        sidebar_vbox = QtWidgets.QVBoxLayout(sidebar)
        sidebar_vbox.setContentsMargins(0, 0, 0, 0)
        sidebar_vbox.setSpacing(0)
        sidebar_vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)

        # logo
        logo_container = QtWidgets.QWidget()
        logo_container.setFixedHeight(82)
        logo_container.setStyleSheet("background-color: transparent;")
        logo_vbox = QtWidgets.QVBoxLayout(logo_container)
        logo_vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        logo_vbox.setContentsMargins(0, 0, 0, 0)
        self.sidebar_logo = _SidebarLogoWidget(_pic_path("白色图标.png"))
        self.sidebar_logo.clicked.connect(self._go_to_start_window)
        logo_vbox.addWidget(
            self.sidebar_logo,
            alignment=QtCore.Qt.AlignmentFlag.AlignCenter,
        )
        sidebar_vbox.addWidget(logo_container)
        sidebar_vbox.addSpacing(20)

        # help button
        help_section = QtWidgets.QWidget()
        help_vbox = QtWidgets.QVBoxLayout(help_section)
        help_vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        help_vbox.setContentsMargins(0, 8, 0, 8)
        
        self.sidebar_help_btn = QtWidgets.QPushButton("帮助")
        self.sidebar_help_btn.setFixedSize(60, 60)
        self.sidebar_help_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                color: #e5e7eb;
                font-size: 11pt;
                font-weight: 500;
                border-radius: 8px;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.1);
            }
        """)
        help_vbox.addWidget(self.sidebar_help_btn, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        sidebar_vbox.addWidget(help_section)

        # settings button
        settings_section = QtWidgets.QWidget()
        settings_vbox = QtWidgets.QVBoxLayout(settings_section)
        settings_vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        settings_vbox.setContentsMargins(0, 8, 0, 8)

        self.sidebar_settings_btn = QtWidgets.QPushButton("设置")
        self.sidebar_settings_btn.setFixedSize(60, 60)
        self.sidebar_settings_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                color: #e5e7eb;
                font-size: 11pt;
                font-weight: 500;
                border-radius: 8px;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.1);
            }
            QPushButton:pressed {
                background-color: rgba(255, 255, 255, 0.15);
            }
        """)
        settings_vbox.addWidget(self.sidebar_settings_btn, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        sidebar_vbox.addWidget(settings_section)

        # 连接设置按钮点击事件
        self.sidebar_settings_btn.clicked.connect(self.show_settings_dialog)

        # 连接帮助按钮点击事件
        self.sidebar_help_btn.clicked.connect(self.show_help_menu)
        sidebar_vbox.addStretch()

        root_hbox.addWidget(sidebar)

        # ── right content area ─────────────────────────────────────────────
        content_area = QtWidgets.QWidget()
        content_area.setStyleSheet("background-color: #f0f2f5;")
        content_vbox = QtWidgets.QVBoxLayout(content_area)
        content_vbox.setContentsMargins(40, 28, 40, 28)
        content_vbox.setSpacing(0)

        page_title = QtWidgets.QLabel("BGI Brainiverse Studio")
        page_title.setStyleSheet(
            "font-size: 16pt; font-weight: bold; color: #1a2035; background: transparent;"
        )
        content_vbox.addWidget(page_title)
        content_vbox.addSpacing(24)

        # scrollable area so the card is always accessible regardless of window height
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setStyleSheet("""
            QScrollArea {
                background: transparent;
                border: none;
            }
            QScrollArea > QWidget > QWidget {
                background: transparent;
            }
            QScrollBar:vertical {
                background: #f5f6f8;
                width: 6px;
                border-radius: 3px;
            }
            QScrollBar::handle:vertical {
                background: #c1c1c1;
                min-height: 30px;
                border-radius: 3px;
            }
            QScrollBar::handle:vertical:hover {
                background: #a1a1a1;
            }
            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar::add-page:vertical,
            QScrollBar::sub-page:vertical {
                background: none;
            }
        """)

        scroll_widget = QtWidgets.QWidget()
        scroll_widget.setStyleSheet("background: transparent;")
        scroll_vbox = QtWidgets.QVBoxLayout(scroll_widget)
        scroll_vbox.setContentsMargins(0, 0, 0, 0)
        scroll_vbox.setSpacing(0)

        # centre the form card horizontally
        card_hbox = QtWidgets.QHBoxLayout()
        card_hbox.addStretch()

        # ── form card ──────────────────────────────────────────────────────
        card = QtWidgets.QFrame()
        card.setFixedWidth(540)
        card.setStyleSheet("""
            QFrame#card {
                background-color: #ffffff;
                border-radius: 12px;
                border: 1px solid #e8eaed;
            }
        """)
        card.setObjectName("card")
        card_vbox = QtWidgets.QVBoxLayout(card)
        card_vbox.setContentsMargins(40, 36, 40, 36)
        card_vbox.setSpacing(0)

        # card title
        card_title = QtWidgets.QLabel("创建新项目")
        card_title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        card_title.setStyleSheet(
            "font-size: 17pt; font-weight: bold; color: #1a2035;"
            "border: none; background: transparent;"
        )
        card_vbox.addWidget(card_title)
        card_vbox.addSpacing(28)

        # ── 项目名称 ───────────────────────────────────────────────────────
        self.label = QtWidgets.QLabel()
        self.label.setObjectName("label")
        self.label.setStyleSheet(
            "font-size: 9pt; font-weight: 600; color: #4a5568;"
            "border: none; background: transparent;"
        )
        card_vbox.addWidget(self.label)
        card_vbox.addSpacing(6)

        self.lineEdit = QtWidgets.QLineEdit()
        self.lineEdit.setObjectName("lineEdit")
        self.lineEdit.setFixedHeight(42)
        self.lineEdit.setPlaceholderText("例如：Exp_202311_S1")
        self.lineEdit.setStyleSheet(_input_style())
        card_vbox.addWidget(self.lineEdit)
        card_vbox.addSpacing(20)

        # ── 输入路径 (dynamic rows) ────────────────────────────────────────
        self.label_2 = QtWidgets.QLabel()
        self.label_2.setObjectName("label_2")
        self.label_2.setStyleSheet(
            "font-size: 9pt; font-weight: 600; color: #4a5568;"
            "border: none; background: transparent;"
        )
        card_vbox.addWidget(self.label_2)
        card_vbox.addSpacing(6)

        self.inputPathsContainer = QtWidgets.QWidget()
        self.inputPathsContainer.setStyleSheet("background: transparent; border: none;")
        self.inputPathsLayout = QtWidgets.QVBoxLayout(self.inputPathsContainer)
        self.inputPathsLayout.setContentsMargins(0, 0, 0, 0)
        self.inputPathsLayout.setSpacing(8)

        self.input_path_rows = []
        self.firstInputRow = self._create_input_path_row()
        self.inputPathsLayout.addWidget(self.firstInputRow)
        self.input_path_rows.append(self.firstInputRow)
        self._update_remove_buttons()  # 初始状态：隐藏删除按钮

        self.addInputButton = QtWidgets.QPushButton("+ 添加输入数据")
        self.addInputButton.setFixedSize(140, 32)
        self.addInputButton.setStyleSheet("""
            QPushButton {
                background-color: #eaf9f6;
                color: #19c5ab;
                border: 1px solid #19c5ab;
                border-radius: 6px;
                font-size: 9pt;
                font-weight: 600;
            }
            QPushButton:hover  { background-color: #d2f4ee; }
            QPushButton:pressed { background-color: #b8edea; }
        """)
        self.addInputButton.clicked.connect(self.add_input_path)
        self.inputPathsLayout.addWidget(
            self.addInputButton, 0, QtCore.Qt.AlignmentFlag.AlignLeft
        )

        card_vbox.addWidget(self.inputPathsContainer)
        card_vbox.addSpacing(20)

        # ── 输出文件夹路径 ─────────────────────────────────────────────────
        self.label_3 = QtWidgets.QLabel()
        self.label_3.setObjectName("label_3")
        self.label_3.setStyleSheet(
            "font-size: 9pt; font-weight: 600; color: #4a5568;"
            "border: none; background: transparent;"
        )
        card_vbox.addWidget(self.label_3)
        card_vbox.addSpacing(6)

        output_row = QtWidgets.QHBoxLayout()
        output_row.setSpacing(10)

        self.lineEdit_3 = QtWidgets.QLineEdit()
        self.lineEdit_3.setObjectName("lineEdit_3")
        self.lineEdit_3.setFixedHeight(42)
        self.lineEdit_3.setPlaceholderText("/data/output/...")
        self.lineEdit_3.setStyleSheet(_input_style())

        self.pushButton_4 = QtWidgets.QPushButton("浏览")
        self.pushButton_4.setObjectName("pushButton_4")
        self.pushButton_4.setFixedSize(72, 42)
        self.pushButton_4.setAutoDefault(False)
        self.pushButton_4.setStyleSheet(_browse_btn_style())
        self.pushButton_4.clicked.connect(self.selectfile_4)

        output_row.addWidget(self.lineEdit_3)
        output_row.addWidget(self.pushButton_4)
        card_vbox.addLayout(output_row)
        card_vbox.addSpacing(32)

        # ── confirm button ─────────────────────────────────────────────────
        self.pushButton = QtWidgets.QPushButton()
        self.pushButton.setObjectName("pushButton")
        self.pushButton.setFixedHeight(48)
        self.pushButton.setAutoDefault(False)
        self.pushButton.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab;
                color: white;
                border: none;
                border-radius: 10px;
                font-size: 12pt;
                font-weight: 600;
            }
            QPushButton:hover  { background-color: #15b09a; }
            QPushButton:pressed { background-color: #119e8a; }
        """)
        self.pushButton.clicked.connect(self.on_button_clicked)
        card_vbox.addWidget(self.pushButton)

        card_hbox.addWidget(card)
        card_hbox.addStretch()
        scroll_vbox.addLayout(card_hbox)
        scroll_vbox.addStretch()

        scroll.setWidget(scroll_widget)
        content_vbox.addWidget(scroll)

        root_hbox.addWidget(content_area)

        self.retranslateUi(CreateNewProject)
        QtCore.QMetaObject.connectSlotsByName(CreateNewProject)

    # ── input row factory ──────────────────────────────────────────────────

    def _create_input_path_row(self):
        """Create a single input-path row widget (path + name)."""
        row = QtWidgets.QWidget()
        row.setStyleSheet("background: transparent; border: none;")
        hbox = QtWidgets.QHBoxLayout(row)
        hbox.setContentsMargins(0, 0, 0, 0)
        hbox.setSpacing(8)

        path_input = QtWidgets.QLineEdit()
        path_input.setFixedHeight(42)
        path_input.setPlaceholderText("/data/raw_data/...")
        path_input.setStyleSheet(_input_style())

        browse_btn = QtWidgets.QPushButton("浏览")
        browse_btn.setFixedSize(60, 42)
        browse_btn.setStyleSheet(_browse_btn_style())

        name_lbl = QtWidgets.QLabel("实验标签:")
        name_lbl.setStyleSheet(
            "font-size: 9pt; color: #555; background: transparent; border: none;"
        )

        name_input = QtWidgets.QLineEdit()
        name_input.setFixedHeight(42)
        name_input.setFixedWidth(110)
        name_input.setPlaceholderText("命名此数据")
        name_input.setStyleSheet(_input_style())

        remove_btn = QtWidgets.QPushButton("−")
        remove_btn.setFixedSize(36, 42)
        remove_btn.setStyleSheet("""
            QPushButton {
                background-color: #fee2e2;
                color: #dc2626;
                border: 1px solid #fca5a5;
                border-radius: 8px;
                font-size: 14pt;
                font-weight: bold;
            }
            QPushButton:hover  { background-color: #fecaca; }
            QPushButton:pressed { background-color: #fca5a5; }
        """)

        # wire up callbacks
        browse_btn.clicked.connect(lambda: self._select_input_folder(path_input, name_input))
        remove_btn.clicked.connect(lambda: self._remove_input_row(row))

        # auto-fill name from path
        path_input.textChanged.connect(
            lambda txt: name_input.setText(os.path.basename(txt.strip()))
            if txt.strip() and not name_input.text()
            else None
        )

        # store cross-references
        path_input.name_input = name_input

        hbox.addWidget(path_input, 1)
        hbox.addWidget(browse_btn)
        hbox.addWidget(name_lbl)
        hbox.addWidget(name_input)
        hbox.addWidget(remove_btn)

        return row

    # ── dynamic row management ─────────────────────────────────────────────

    def add_input_path(self):
        new_row = self._create_input_path_row()
        idx = self.inputPathsLayout.indexOf(self.addInputButton)
        self.inputPathsLayout.insertWidget(idx, new_row)
        self.input_path_rows.append(new_row)
        # 多条输入时，所有行都显示删除按钮
        self._update_remove_buttons()

    def _remove_input_row(self, row_widget):
        if len(self.input_path_rows) <= 1:
            show_info(self, "提示", "至少需要一个数据输入路径")
            return
        self.inputPathsLayout.removeWidget(row_widget)
        row_widget.deleteLater()
        self.input_path_rows.remove(row_widget)
        # 更新删除按钮显示状态
        self._update_remove_buttons()

    def _update_remove_buttons(self):
        """根据输入路径数量更新删除按钮的显示状态：>=2条显示，1条隐藏"""
        show = len(self.input_path_rows) > 1
        for row in self.input_path_rows:
            hbox = row.layout()
            if hbox is None:
                continue
            # 查找删除按钮（文本为"−"的按钮）
            for i in range(hbox.count()):
                widget = hbox.itemAt(i).widget()
                if isinstance(widget, QtWidgets.QPushButton) and widget.text() == "−":
                    widget.setVisible(show)
                    break

    # ── file dialogs ───────────────────────────────────────────────────────

    def _validate_input_path(self, path: str) -> tuple[bool, str]:
        """验证输入路径是否包含 Raw 文件夹、.h5 或 .brw 文件。

        .brw 为 3Brain (CorePlate™) 原始数据格式。

        Returns:
            (is_valid, error_message)
        """
        has_raw = False
        has_h5 = False
        has_brw = False

        try:
            for entry in os.listdir(path):
                entry_lower = entry.lower()
                full_path = os.path.join(path, entry)
                if os.path.isdir(full_path) and entry_lower == "raw":
                    has_raw = True
                    break
                if os.path.isfile(full_path) and entry_lower.endswith(".h5"):
                    has_h5 = True
                if os.path.isfile(full_path) and entry_lower.endswith(".brw"):
                    has_brw = True
        except OSError:
            return False, f"无法读取路径内容：{path}"

        if has_raw or has_h5 or has_brw:
            return True, ""

        return (
            False,
            "所选文件夹不包含有效的原始数据（需包含 Raw 子文件夹、.h5 或 .brw 文件），请重新选择。",
        )

    def _select_input_folder(self, path_input, name_input):
        fd = QFileDialog(self)
        fd.setFileMode(QFileDialog.FileMode.Directory)
        if fd.exec():
            folder = fd.selectedFiles()[0]
            if os.path.isdir(folder):
                valid, msg = self._validate_input_path(folder)
                if valid:
                    path_input.setText(folder)
                    if not name_input.text():
                        name_input.setText(os.path.basename(folder))
                else:
                    show_warning(self, "数据格式错误", msg)
            else:
                show_warning(self, "路径错误", "当前文件夹不存在，请检查文件路径")

    def selectfile_4(self):
        fd = QFileDialog(self)
        fd.setFileMode(QFileDialog.FileMode.Directory)
        if fd.exec():
            folder = fd.selectedFiles()[0]
            if os.path.isdir(folder):
                self.lineEdit_3.setText(folder)
            else:
                show_warning(self, "路径错误", "当前文件夹不存在，请检查文件路径")

    # ── data helpers ───────────────────────────────────────────────────────

    def get_all_input_paths(self):
        """Return list of (path, name) tuples from dynamic input rows."""
        result = []
        for row in self.input_path_rows:
            path_edit = row.findChild(QtWidgets.QLineEdit)
            if not path_edit:
                continue
            path = path_edit.text().strip()
            if not path:
                continue
            name_edit = getattr(path_edit, "name_input", None)
            name = name_edit.text().strip() if name_edit else ""
            if not name:
                name = os.path.basename(path)
            if not os.path.isdir(path):
                show_warning(self, "路径错误", f"路径不存在：{path}")
                return []
            valid, msg = self._validate_input_path(path)
            if not valid:
                show_warning(self, "数据格式错误", msg)
                return []
            result.append((path, name))
        return result

    # ── business logic ─────────────────────────────────────────────────────

    def createfile(self):
        NewProject_name = self.lineEdit.text().strip()
        input_data = self.get_all_input_paths()
        output_path = self.lineEdit_3.text().strip()

        if not NewProject_name or not input_data or not output_path:
            show_warning(self, "输入错误", "所有字段必须填写，且至少有一个有效的输入路径")
            return False

        names = [name for _, name in input_data]
        if len(names) != len(set(names)):
            show_warning(self, "命名重复", "数据名称必须唯一，请修改重复的名称")
            return False

        new_folder_path = os.path.join(output_path, NewProject_name)
        if os.path.exists(new_folder_path):
            show_warning(
                self, "文件夹已存在", f"文件夹 {new_folder_path} 已存在，请选择其他名称。",
            )
            return False

        new_folder_path = file_process.create_dir(output_path, NewProject_name)
        original_path = None
        for _input_path, data_name in input_data:
            input_target_dir = file_process.create_dir(new_folder_path, data_name)
            original_path = file_process.create_dir(input_target_dir, "raw")

            readme_candidates = ["Readme.json", "README.json", "readme.json"]
            readme_input_file = None
            for candidate in readme_candidates:
                candidate_path = os.path.join(_input_path, candidate)
                if os.path.isfile(candidate_path):
                    readme_input_file = candidate_path
                    break

            if readme_input_file:
                file_process.copy_file(readme_input_file, original_path)

        # 生成初始 DATA_information.txt（label -> source_path 映射）
        # 转换完成后会被更新为包含 duration 和采样率的完整版本
        self._write_initial_data_information(new_folder_path, input_data)

        return bool(new_folder_path and original_path)

    def _write_initial_data_information(self, project_dir, input_data):
        """项目创建时生成初始 DATA_information.txt（不含 duration/sampling_rate）。"""
        out_file = os.path.join(project_dir, "DATA_information.txt")
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        project_name = os.path.basename(project_dir)

        lines = []
        lines.append("# ==========================================================")
        lines.append("# Project Order Summary (AUTO-GENERATED, READ-ONLY)")
        lines.append("# Do NOT modify this file.")
        lines.append("# ==========================================================")
        lines.append(f"# Project name     : {project_name}")
        lines.append(f"# Data format      : N/A")
        lines.append(f"# Sampling rate    : N/A")
        lines.append(f"# Generated at     : {now}")
        lines.append("# ==========================================================\n")
        lines.append("# index | label | time(ms) | source_path")
        lines.append("-" * 110)

        for idx, (src_path, label) in enumerate(input_data, start=1):
            abs_src = os.path.abspath(src_path)
            lines.append(f"{idx:<6} | {label:<20} | {'N/A':<12} | {abs_src}")

        content = "\n".join(lines) + "\n"
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"[INFO] 已生成初始 DATA_information.txt：{out_file}")

    def show_workline(self):
        NewProject_name = self.lineEdit.text().strip()
        input_data = self.get_all_input_paths()
        src_data_path = [path for path, _ in input_data]
        sub_project_name = [name for _, name in input_data]
        output_path = self.lineEdit_3.text().strip()
        self.workline_win = workline.Ui_workline(
            src_data_path, sub_project_name, output_path, NewProject_name,
            start_window=self.start_window
        )
        self.workline_win.show()
        self._center_on_parent(self.workline_win)
        # 关闭启动窗口
        self._closing_from_workline = True
        if self.start_window:
            self.start_window.close()
        self.close()

    def on_button_clicked(self):
        if self.createfile():
            self.show_workline()

    def menu_click(self, m):
        """处理菜单点击事件（按 userData 判断，兼容语言切换）"""
        key = m.data() if m.data() is not None else m.text()
        if key == "版权信息":
            self.copyright = UI_copyright.Ui_Copyright()
            self.copyright.show()
            self._center_on_parent(self.copyright)

    def show_help_menu(self):
        """显示帮助菜单"""
        # 创建临时菜单
        help_menu = QtWidgets.QMenu(self)
        help_menu.setStyleSheet("""
            QMenu {
                background-color: white;
                border: 1px solid #d1d5db;
                border-radius: 8px;
                padding: 8px 0px;
            }
            QMenu::item {
                padding: 8px 24px;
                font-size: 10pt;
                color: #374151;
            }
            QMenu::item:selected {
                background-color: #f3f4f6;
            }
            QMenu::separator {
                height: 1px;
                background: #e5e7eb;
                margin: 4px 8px;
            }
        """)
        
        # 添加菜单项
        copyright_action = help_menu.addAction(tr("版权信息"))
        copyright_action.setData("版权信息")
        
        # 在按钮下方显示菜单
        pos = self.sidebar_help_btn.mapToGlobal(
            QtCore.QPoint(0, self.sidebar_help_btn.height()))
        action = help_menu.exec(pos)
        
        # 处理菜单选择
        if action:
            self.menu_click(action)

    def show_settings_dialog(self):
        """打开设置对话框（语言切换等）"""
        dialog = SettingsDialog(self)
        dialog.exec()

    def _go_to_start_window(self):
        """点击左侧 logo 返回启动窗口"""
        if self.start_window:
            self.start_window.show()
        self.close()

    def closeEvent(self, event):
        """处理窗口关闭事件，返回到启动窗口"""
        # 如果是从 show_workline 进入的，则不显示启动窗口
        if getattr(self, '_closing_from_workline', False):
            event.accept()
            return
        if self.start_window:
            self.start_window.show()
        event.accept()

    # ── translations ───────────────────────────────────────────────────────

    def retranslateUi(self, CreateNewProject):
        _tr = QtCore.QCoreApplication.translate
        CreateNewProject.setWindowTitle(_tr("workline", "BGI Brainiverse Studio"))
        self.label.setText(_tr("CreateNewProject", "项目名称"))
        self.label_2.setText(_tr("CreateNewProject", "原始数据路径"))
        self.label_3.setText(_tr("CreateNewProject", "输出文件夹路径"))
        self.pushButton.setText(_tr("CreateNewProject", "确认创建"))


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    ui = Ui_CreateNewProject()
    ui.show()
    sys.exit(app.exec())
