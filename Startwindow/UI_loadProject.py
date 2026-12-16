from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtWidgets import QMainWindow, QFileDialog
import workline.UI_workline as workline
import os
import re
import help_information.UI_copyright as UI_copyright
from workline.tab3_data_kilosort.run_sorting_cli import show_info, show_warning, show_error
from util.i18n import SettingsDialog, tr


# ---------------------------------------------------------------------------
# Helper function for cross-platform picture paths
# ---------------------------------------------------------------------------
from util.resource_path import pic_path as _pic_path


# ---------------------------------------------------------------------------
# Sidebar helpers (same visual language as CreateNewProject)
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
# Main window
# ---------------------------------------------------------------------------

class Ui_LoadProject(QMainWindow):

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
        CreateNewProject.setMinimumSize(800, 520)

        CreateNewProject.setWindowIcon(QtGui.QIcon(_pic_path("新图标_256.png")))

        geo = QtWidgets.QApplication.primaryScreen().availableGeometry()
        CreateNewProject.move(
            (geo.width() - 960) // 2,
            (geo.height() - 720) // 2,
        )

        # ── root widget (horizontal split) ────────────────────────────────
        root = QtWidgets.QWidget()
        root_hbox = QtWidgets.QHBoxLayout(root)
        root_hbox.setContentsMargins(0, 0, 0, 0)
        root_hbox.setSpacing(0)
        CreateNewProject.setCentralWidget(root)

        # ── dark sidebar ───────────────────────────────────────────────────
        sidebar = QtWidgets.QWidget()
        sidebar.setFixedWidth(82)
        sidebar.setStyleSheet("background-color: #1a2035;")
        sb_vbox = QtWidgets.QVBoxLayout(sidebar)
        sb_vbox.setContentsMargins(0, 0, 0, 0)
        sb_vbox.setSpacing(0)
        sb_vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)

        # logo
        logo_container = QtWidgets.QWidget()
        logo_container.setFixedHeight(82)
        logo_container.setStyleSheet("background: transparent;")
        lc_vbox = QtWidgets.QVBoxLayout(logo_container)
        lc_vbox.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        lc_vbox.setContentsMargins(0, 0, 0, 0)
        self.sidebar_logo = _SidebarLogoWidget(_pic_path("白色图标.png"))
        self.sidebar_logo.clicked.connect(self._go_to_start_window)
        lc_vbox.addWidget(
            self.sidebar_logo,
            alignment=QtCore.Qt.AlignmentFlag.AlignCenter,
        )
        sb_vbox.addWidget(logo_container)
        sb_vbox.addSpacing(20)

        # help button
        help_sec = QtWidgets.QWidget()
        help_vbox = QtWidgets.QVBoxLayout(help_sec)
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
        sb_vbox.addWidget(help_sec)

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
        sb_vbox.addWidget(settings_section)

        # 连接设置按钮点击事件
        self.sidebar_settings_btn.clicked.connect(self.show_settings_dialog)

        # 连接帮助按钮点击事件
        self.sidebar_help_btn.clicked.connect(self.show_help_menu)
        sb_vbox.addStretch()

        root_hbox.addWidget(sidebar)

        # ── content area ───────────────────────────────────────────────────
        content_area = QtWidgets.QWidget()
        content_area.setStyleSheet("background-color: #f0f2f5;")
        ca_vbox = QtWidgets.QVBoxLayout(content_area)
        ca_vbox.setContentsMargins(40, 28, 40, 28)
        ca_vbox.setSpacing(0)

        page_title = QtWidgets.QLabel("BGI Brainiverse Studio")
        page_title.setStyleSheet(
            "font-size: 16pt; font-weight: bold; color: #1a2035; background: transparent;"
        )
        ca_vbox.addWidget(page_title)
        ca_vbox.addSpacing(24)

        # centre the card
        card_hbox = QtWidgets.QHBoxLayout()
        card_hbox.addStretch()

        # ── form card ──────────────────────────────────────────────────────
        card = QtWidgets.QFrame()
        card.setFixedWidth(540)
        card.setStyleSheet("""
            QFrame {
                background-color: #ffffff;
                border-radius: 12px;
                border: 1px solid #e8eaed;
            }
        """)
        card_vbox = QtWidgets.QVBoxLayout(card)
        card_vbox.setContentsMargins(40, 36, 40, 36)
        card_vbox.setSpacing(0)

        # card title
        card_title = QtWidgets.QLabel("打开项目")
        card_title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        card_title.setStyleSheet(
            "font-size: 17pt; font-weight: bold; color: #1a2035;"
            "border: none; background: transparent;"
        )
        card_vbox.addWidget(card_title)
        card_vbox.addSpacing(32)

        # field label
        self.label_2 = QtWidgets.QLabel()
        self.label_2.setObjectName("label_2")
        self.label_2.setStyleSheet(
            "font-size: 9pt; font-weight: 600; color: #4a5568;"
            "border: none; background: transparent;"
        )
        card_vbox.addWidget(self.label_2)
        card_vbox.addSpacing(6)

        # path input + browse button row
        path_row = QtWidgets.QHBoxLayout()
        path_row.setSpacing(10)

        self.lineEdit_2 = QtWidgets.QLineEdit()
        self.lineEdit_2.setObjectName("lineEdit_2")
        self.lineEdit_2.setFixedHeight(42)
        self.lineEdit_2.setPlaceholderText("/data/raw_data/...")
        self.lineEdit_2.setStyleSheet(_input_style())

        self.pushButton_3 = QtWidgets.QPushButton("浏览")
        self.pushButton_3.setObjectName("pushButton_3")
        self.pushButton_3.setFixedSize(72, 42)
        self.pushButton_3.setAutoDefault(False)
        self.pushButton_3.setStyleSheet(_browse_btn_style())
        self.pushButton_3.clicked.connect(self.selectfile)

        path_row.addWidget(self.lineEdit_2)
        path_row.addWidget(self.pushButton_3)
        card_vbox.addLayout(path_row)
        card_vbox.addSpacing(36)

        # confirm button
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
        ca_vbox.addLayout(card_hbox)
        ca_vbox.addStretch()

        root_hbox.addWidget(content_area)

        self.retranslateUi(CreateNewProject)
        QtCore.QMetaObject.connectSlotsByName(CreateNewProject)

    def retranslateUi(self, CreateNewProject):
        _tr = QtCore.QCoreApplication.translate
        CreateNewProject.setWindowTitle(_tr("workline", "BGI Brainiverse Studio"))
        self.label_2.setText(_tr("CreateNewProject", "选择文件夹路径"))
        self.pushButton.setText(_tr("CreateNewProject", "确认并打开"))

    # ── file dialog ────────────────────────────────────────────────────────

    def selectfile(self):
        fd = QFileDialog()
        fd.setFileMode(QFileDialog.FileMode.Directory)
        if fd.exec():
            folder_path = fd.selectedFiles()[0]
            if os.path.isdir(folder_path):
                self.lineEdit_2.setText(folder_path)
            else:
                show_warning(self, "路径错误", "当前文件夹不存在，请检查文件路径")

    # ── business logic ─────────────────────────────────────────────────────

    def loadfile(self):
        NewProject_path = self.lineEdit_2.text()

        if not NewProject_path:
            show_warning(self, "输入错误", "输入内容不能为空")
            return False

        if not os.path.exists(NewProject_path):
            show_warning(self, "路径错误", "当前文件夹不存在，请检查文件路径")
            return False

        self.sub_folders = [
            f for f in os.listdir(NewProject_path)
            if os.path.isdir(os.path.join(NewProject_path, f))
        ]
        return True

    def read_source_paths_with_regex(self, info_file_path):
        if not os.path.exists(info_file_path):
            return []

        with open(info_file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        pattern = r'(\d+)\s*\|\s*([^|]+)\s*\|\s*([^|]+)\s*\|\s*(.+)'
        source_info_list = []
        data_section_started = False

        for line in content.split('\n'):
            line = line.strip()
            if "index | label | time" in line:
                data_section_started = True
                continue
            if data_section_started:
                if line.startswith('-'):
                    continue
                match = re.match(pattern, line)
                if match:
                    source_path = match.group(4).strip()
                    if os.path.exists(source_path):
                        source_info_list.append({
                            "index": int(match.group(1)),
                            "label": match.group(2).strip(),
                            "time": match.group(3).strip(),
                            "source_path": source_path,
                        })

        return source_info_list

    def show_workline(self):
        NewProject_name = os.path.basename(self.lineEdit_2.text())
        output_path = os.path.dirname(self.lineEdit_2.text())
        DATA_information_path = os.path.join(
            output_path, NewProject_name, "DATA_information.txt"
        )
        source_info_list = self.read_source_paths_with_regex(DATA_information_path)
        src_data_path = [item["source_path"] for item in source_info_list]
        self.workline = workline.Ui_workline(
            src_data_path, self.sub_folders, output_path, NewProject_name,
            start_window=self.start_window
        )
        self.workline.show()
        self._center_on_parent(self.workline)
        self._workline_opened = True
        if self.start_window:
            self.start_window.close()
        self.close()

    def on_button_clicked(self):
        if self.loadfile():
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
        if self.start_window and not getattr(self, '_workline_opened', False):
            self.start_window.show()
        event.accept()


if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    ui = Ui_LoadProject()
    ui.show()
    sys.exit(app.exec())
