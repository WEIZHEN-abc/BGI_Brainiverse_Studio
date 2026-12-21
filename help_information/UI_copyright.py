from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QScrollArea, QFrame
import os

from util.i18n import tr


class Ui_Copyright(QWidget):
    
    def __init__(self):
        super(Ui_Copyright, self).__init__()
        self.setupUi(self)
    
    def _pic_path(self, filename):
        """Get the absolute path to a picture file, relative to the project root."""
        from util.resource_path import pic_path
        return pic_path(filename)
        
    def setupUi(self, Copyright):
        Copyright.setObjectName("Copyright")
        Copyright.resize(520, 440)
        Copyright.setMinimumSize(460, 380)
        
        # 居中显示
        geo = QtWidgets.QApplication.primaryScreen().availableGeometry()
        Copyright.move(
            (geo.width() - 520) // 2,
            (geo.height() - 440) // 2,
        )
        
        # 设置窗口背景色
        Copyright.setStyleSheet("background-color: #ffffff;")
        Copyright.setWindowTitle("BGI Brainiverse Studio - 版权信息")
        Copyright.setWindowIcon(QtGui.QIcon(self._pic_path("新图标_256.png")))
        
        # 主垂直布局
        main_layout = QVBoxLayout(Copyright)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(10)
        
        # 创建滚动区域
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        
        # 滚动区域的容器
        scroll_widget = QWidget()
        scroll_vbox = QVBoxLayout(scroll_widget)
        scroll_vbox.setContentsMargins(0, 0, 0, 0)
        scroll_vbox.setSpacing(0)
        
        # 卡片容器
        card = QFrame()
        card.setObjectName("copyrightCard")
        card.setStyleSheet("""
            QFrame#copyrightCard {
                background-color: transparent;
                border: none;
            }
        """)
        card_vbox = QVBoxLayout(card)
        card_vbox.setContentsMargins(0, 0, 0, 0)
        card_vbox.setSpacing(18)
        
        # 标题
        card_title = QLabel("版权信息")
        card_title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        card_title.setStyleSheet(
            "font-size: 18pt; font-weight: bold; color: #1a2035; margin: 12px 0 6px 0;"
        )
        card_vbox.addWidget(card_title)
        
        # 副标题
        subtitle = QLabel("关于本软件")
        subtitle.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        subtitle.setStyleSheet(
            "font-size: 9pt; color: #718096; margin: 0 0 18px 0;"
        )
        card_vbox.addWidget(subtitle)
        
        # 应用名称
        app_name = QLabel("BGI Brainiverse Studio")
        app_name.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        app_name.setStyleSheet(
            "font-size: 22pt; font-weight: bold; "
            "color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #19c5ab, stop:1 #0097e6); "
            "margin: 8px 0;"
        )
        card_vbox.addWidget(app_name)
        
        # 版本号
        version_label = QLabel("多通道神经电生理离线分析平台 | V2.16.4")
        version_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        version_label.setStyleSheet(
            "font-size: 9pt; color: #a0aec0; margin: 0 0 20px 0;"
        )
        version_label.setWordWrap(True)
        card_vbox.addWidget(version_label)

        # 开发团队
        team_label = QLabel(tr("Developed by: Brain-on-Chip team (BGI Group)"))
        team_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        team_label.setStyleSheet(
            "font-size: 10pt; color: #2d3748; margin: 0 0 18px 0;"
        )
        team_label.setWordWrap(True)
        card_vbox.addWidget(team_label)

        # 开源许可声明（GPLv3：交互界面需展示 Appropriate Legal Notices）
        license_label = QLabel(tr("Free software under GNU GPL v3.0 — no warranty; see LICENSE"))
        license_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        license_label.setStyleSheet(
            "font-size: 9pt; color: #718096; margin: 0 0 6px 0;"
        )
        license_label.setWordWrap(True)
        card_vbox.addWidget(license_label)
        
        # 分隔线
        separator = QFrame()
        separator.setFixedHeight(1)
        separator.setStyleSheet("background-color: #e2e8f0;")
        card_vbox.addWidget(separator)
        card_vbox.addSpacing(12)
        
        # 致谢（带链接）
        info_3 = QLabel(tr("致谢：本软件使用 <a href='https://github.com/SpikeInterface/spikeinterface' style='color: #19c5ab; text-decoration: none; font-weight: 600;'>spikeinterface</a> 开源包进行数据分析"))
        info_3.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        info_3.setStyleSheet(
            "font-size: 10pt; color: #2d3748; margin: 6px 0;"
        )
        info_3.setWordWrap(True)
        info_3.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse | 
            QtCore.Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        info_3.setOpenExternalLinks(True)
        card_vbox.addWidget(info_3)
        
        card_vbox.addStretch()
        scroll_vbox.addWidget(card)
        scroll.setWidget(scroll_widget)
        main_layout.addWidget(scroll)
        
        self.retranslateUi(Copyright)
        QtCore.QMetaObject.connectSlotsByName(Copyright)

    def retranslateUi(self, Copyright):
        _translate = QtCore.QCoreApplication.translate
        Copyright.setWindowTitle(_translate("workline", "BGI Brainiverse Studio - 版权信息"))


if __name__ == "__main__":
    import sys
    app = QtWidgets.QApplication(sys.argv)
    window = Ui_Copyright()
    window.show()
    sys.exit(app.exec())
