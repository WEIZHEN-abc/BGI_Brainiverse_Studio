import os
import re
from PySide6.QtWidgets import QApplication, QMainWindow, QPushButton, QWidget, QVBoxLayout, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QFileDialog, QScrollArea, QScrollBar, QCheckBox
from workline.tab3_data_kilosort.run_sorting_cli import show_info, show_warning, show_error, ask_yes_no, CustomProgressDialog
from util.i18n import tr
from PySide6.QtCore import Qt, QSize, QRect, QPoint, QEvent
from PySide6.QtGui import QFont, QIcon
import sys

# 导入绘图函数
from ..elephant_plot.raster_plot import plot_raster
from ..elephant_plot.mean_firing_rates import plot_firing_rates
from ..elephant_plot.spike_train_distribution import plot_spike_train_distribution
from ..elephant_plot.pairwise_correlation import plot_pairwise_correlation
from ..elephant_plot.cross_correlation import plot_cross_correlation
from ..elephant_plot.firing_rate_time_series import plot_firing_rate_time_series
from ..elephant_plot.activity_pattern import plot_activity_pattern
from ..elephant_plot.firing_rate_distribution_histogram import plot_firing_rate_distribution
from ..elephant_plot.interspike_interval import plot_interspike_interval
from ..elephant_plot.STTC import plot_probe_layout_with_good_channels_and_correlation
from ..elephant_plot.Histogram import plot_style1_heatmap, convert_to_binned_array
from ..elephant_plot.ASSET_analysis import plot_asset_single_heatmap
import numpy as np


class GridButton(QPushButton):
    def __init__(self, row, col, grid_size=16):
        super().__init__()
        self.row = row
        self.col = col
        self.grid_size = grid_size
        self.is_selected = False
        self.is_enabled = True  # 是否有 unit 落在该通道上（可用通道）
        self.is_good_channel = False  # 该通道是否被标为 good（仅用于高亮）
        self._position_number = (row - 1) * grid_size + col  # 预计算位置编号

        # 定义样式表，统一字体大小
        font_size = "7pt"  # 使用7pt字体以适应"行-列"格式
        
        self.normal_style = f"""
            QPushButton {{
                background-color: #e2e8f0;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                font-size: {font_size};
                color: #ffffff;
                font-weight: bold;
                text-align: center;
                padding: 0px;
                margin: 0px;
                min-width: 25px;
                min-height: 25px;
            }}
            QPushButton:hover {{
                background-color: #19c5ab;
                border-color: #19c5ab;
                color: #ffffff;
            }}
        """

        self.selected_style = f"""
            QPushButton {{
                background-color: #0e9981;
                border: 1px solid #0d8a75;
                border-radius: 4px;
                font-size: {font_size};
                color: #ffffff;
                font-weight: bold;
                text-align: center;
                padding: 0px;
                margin: 0px;
                min-width: 25px;
                min-height: 25px;
            }}
            QPushButton:hover {{
                background-color: #0e9981;
                border-color: #0d8a75;
                color: #ffffff;
            }}
        """

        # Style for disabled (non-good) channels
        self.disabled_style = f"""
            QPushButton {{
                background-color: #dddddd;
                border: 1px solid #bbbbbb;
                border-radius: 4px;  /* 恢复圆角以提高美观性 */
                font-size: {font_size};
                color: #aaaaaa;
                font-weight: bold;
                text-align: center;
                padding: 0px;
                margin: 0px;
                min-width: 25px;
                min-height: 25px;
            }}
        """

        # 有 unit 但质量标签为 mua/unsorted 的通道：可用，蓝灰底色
        self.available_style = f"""
            QPushButton {{
                background-color: #a8c0d8;
                border: 1px solid #7a97b5;
                border-radius: 4px;
                font-size: {font_size};
                color: #ffffff;
                font-weight: bold;
                text-align: center;
                padding: 0px;
                margin: 0px;
                min-width: 25px;
                min-height: 25px;
            }}
            QPushButton:hover {{
                background-color: #19c5ab;
                border-color: #19c5ab;
                color: #ffffff;
            }}
        """

        # 质量标签为 good 的通道：琥珀色高亮，便于一眼区分
        self.good_style = f"""
            QPushButton {{
                background-color: #d98d1f;
                border: 1px solid #b57414;
                border-radius: 4px;
                font-size: {font_size};
                color: #ffffff;
                font-weight: bold;
                text-align: center;
                padding: 0px;
                margin: 0px;
                min-width: 25px;
                min-height: 25px;
            }}
            QPushButton:hover {{
                background-color: #19c5ab;
                border-color: #19c5ab;
                color: #ffffff;
            }}
        """

        self.setStyleSheet(self.normal_style)
        self.setText("")
        # 连接点击信号
        self.clicked.connect(self.toggle_selection)
        
        # 优化事件处理
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def sizeHint(self):
        """返回推荐大小"""
        # 统一按钮大小，使32x32和16x16网格中的按钮大小相同
        return QSize(32, 32)  # 统一使用32x32的按钮尺寸

    def minimumSizeHint(self):
        """返回最小大小"""
        # 统一最小尺寸，使32x32和16x16网格中的按钮最小尺寸相同
        return QSize(18, 18)  # 统一使用18x18的最小尺寸

    def enterEvent(self, event):
        """鼠标进入按钮时显示位置信息"""
        # 直接设置文本，不调用父类方法以提高性能
        if self.is_enabled and not self.is_selected:
            self.setText(f"{self.row}-{self.col}")

    def leaveEvent(self, event):
        """鼠标离开按钮时隐藏位置信息"""
        # 只有在未选中状态下才清空文本
        if not self.is_selected and self.is_enabled:
            self.setText("")

    def toggle_selection(self):
        """切换选中状态"""
        if not self.is_enabled:
            return  # Cannot select disabled buttons

        self.is_selected = not self.is_selected
        if self.is_selected:
            self.setStyleSheet(self.selected_style)
            # 选中时显示位置信息，格式为"行-列"
            self.setText(f"{self.row}-{self.col}")
        else:
            self.setStyleSheet(self.good_style if self.is_good_channel else self.available_style)
            # 取消选中时清除文本
            if self.is_enabled:
                self.setText("")
            else:
                # 如果按钮被禁用，显示空文本
                self.setText("")

    def set_channel_enabled(self, enabled):
        """设置通道是否可用（是否有 unit 落在该通道上）"""
        self.is_enabled = enabled
        if not enabled:
            self.setEnabled(False)
            self.setStyleSheet(self.disabled_style)
            self.setText("")
        else:
            self.setEnabled(True)
            if not self.is_selected:
                self.setStyleSheet(self.good_style if self.is_good_channel else self.available_style)

    def set_channel_good(self, is_good):
        """标记该通道的质量标签是否为 good，只影响配色，不影响可用性"""
        self.is_good_channel = bool(is_good)
        if self.is_enabled and not self.is_selected:
            self.setStyleSheet(self.good_style if self.is_good_channel else self.available_style)
            
    def update_position_number(self, grid_size):
        """更新位置编号，当网格大小改变时调用"""
        self.grid_size = grid_size
        self._position_number = (self.row - 1) * grid_size + self.col

class SquareButtonGrid(QGridLayout):
    def __init__(self, grid_size=16):
        super().__init__()
        self.grid_size = grid_size
        
        # 在所有系统上统一设置间距，使32x32和16x16网格间距相同
        self.setSpacing(4)  # 统一使用4像素间距
        
        # 根据网格大小设置不同的边距，使32x32网格有更大的边界间距
        if grid_size == 32:
            self.setContentsMargins(15, 15, 15, 15)  # 32x32网格使用更大的边距
        else:
            self.setContentsMargins(5, 5, 5, 5)  # 16x16网格使用较小的边距
            
        # 启用网格布局的拉伸行为
        for i in range(grid_size):
            self.setColumnStretch(i, 1)
            self.setRowStretch(i, 1)

    def setGeometry(self, rect):
        """重写setGeometry方法以保持正方形比例"""
        # 获取可用空间
        width = rect.width()
        height = rect.height()
        x = rect.x()
        y = rect.y()

        # 计算正方形大小
        size = min(width, height)

        # 居中放置
        new_x = x + (width - size) // 2
        new_y = y + (height - size) // 2

        # 调用父类方法
        super().setGeometry(QRect(new_x, new_y, size, size))


class ScrollableGridContainer(QWidget):
    def __init__(self, grid_size=16):
        super().__init__()
        self.grid_size = grid_size
        
        # 创建主布局
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # 创建滚动区域
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        
        # 设置滚动区域样式
        self.scroll_area.setStyleSheet("""
            QScrollArea {
                border: 0px;
                background-color: transparent;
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
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: none;
            }
            QScrollBar:horizontal {
                background: #f5f6f8;
                height: 6px;
                border-radius: 3px;
            }
            QScrollBar::handle:horizontal {
                background: #c1c1c1;
                min-width: 30px;
                border-radius: 3px;
            }
            QScrollBar::handle:horizontal:hover {
                background: #a1a1a1;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
                width: 0px;
            }
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
                background: none;
            }
        """)
        
        # 创建内容容器
        self.content_widget = QWidget()
        self.content_widget.setObjectName("GridContentWidget")
        
        # 创建网格布局
        self.grid_layout = SquareButtonGrid(grid_size)
        content_layout = QVBoxLayout(self.content_widget)
        content_layout.addLayout(self.grid_layout)
        content_layout.setContentsMargins(5, 5, 5, 5)  # 添加一点边距以确保滚动条不遮挡内容
        
        # 将内容容器放入滚动区域
        self.scroll_area.setWidget(self.content_widget)
        
        # 添加到主布局
        main_layout.addWidget(self.scroll_area)

    def addWidget(self, widget, row, col):
        self.grid_layout.addWidget(widget, row, col)
    
    def update_grid_size(self, new_size):
        """更新网格大小"""
        self.grid_size = new_size
        
        # 暂时阻止界面更新以提高性能
        self.content_widget.setUpdatesEnabled(False)
        
        # 清除内容容器中的旧布局
        content_layout = self.content_widget.layout()
        
        # 如果存在旧的网格布局，先清除其中的所有按钮
        if hasattr(self, 'grid_layout') and self.grid_layout is not None:
            # 清除旧网格布局中的所有按钮
            for i in reversed(range(self.grid_layout.count())):
                item = self.grid_layout.itemAt(i)
                if item is not None:
                    widget = item.widget()
                    if widget is not None:
                        widget.setParent(None)

            # 从内容布局中移除旧网格布局
            content_layout.removeItem(self.grid_layout)
            
            # 删除旧的布局
            self.grid_layout.deleteLater()
        
        # 创建新的网格布局
        self.grid_layout = SquareButtonGrid(new_size)
        
        # 添加新的网格布局到内容容器
        content_layout.addLayout(self.grid_layout)
        
        # 确保布局设置正确，避免空白
        content_layout.setContentsMargins(0, 0, 0, 0)
        
        # 重新启用界面更新并强制刷新
        self.content_widget.setUpdatesEnabled(True)
        self.content_widget.update()
    
    def get_grid_layout(self):
        """获取网格布局"""
        return self.grid_layout
        
    def setGeometry(self, rect):
        super().setGeometry(rect)


class SquareButtonContainer(QWidget):
    def __init__(self):
        super().__init__()
        self.square_layout = SquareButtonGrid()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.addLayout(self.square_layout)

    def addWidget(self, widget, row, col):
        self.square_layout.addWidget(widget, row, col)

    def setGeometry(self, rect):
        super().setGeometry(rect)

    def resizeEvent(self, event):
        """重写resizeEvent来保持正方形"""
        size = min(event.size().width(), event.size().height())
        side = int(size * 0.9)  # 留出一些边距
        x = (event.size().width() - side) // 2
        y = (event.size().height() - side) // 2

        # 设置grid layout的几何形状
        self.square_layout.setGeometry(QRect(x, y, side, side))
        super().resizeEvent(event)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("数据可视化界面")
        from util.resource_path import pic_path
        self.setWindowIcon(QIcon(pic_path("新图标_256.png")))
        # 设置窗口可以调整大小
        self.setMinimumSize(800, 600)
        # 确保窗口具有所有标准按钮（包括最小化、最大化）
        self.setWindowFlags(
            Qt.WindowType.WindowMinMaxButtonsHint |
            Qt.WindowType.WindowCloseButtonHint |
            Qt.WindowType.WindowSystemMenuHint
        )

        # 设置窗口大小
        self.resize(1200, 800)
        # 注意：窗口居中将在显示后通过centerOnScreen方法处理

        # 存储选中的通道
        self.selected_channels = []

        # 存储可用通道（有 unit 落在其上）与 good 通道集合（仅用于高亮）
        self.available_channels = []
        self.good_channel_set = set()
        # 是否只显示质量标签为 good 的通道（由界面勾选框控制）
        self.good_only = False

        # 存储从NWB文件加载的数据
        self.spike_trains = None
        self.binned_array = None
        self.bin_size = None
        self.corr_matrix = None
        self.cch_matrix = None
        
        # 存储当前加载的NWB文件路径
        self.nwb_file_path = None
        
        # 存储时间段信息
        self.segment_info = []  # [(start_time, end_time, label), ...]
        self.is_merged_data = False  # 标记是否为合并数据

        # chart descriptions (keyed by combo text)
        self.chart_descriptions = {
            "Raster Plot": "Raster图以点阵形式展示每个神经元的spike事件，每行代表一个神经元，纵线代表一次放电事件。",
            "神经元个体FiringRate柱状图": "统计并对比各选中神经元在指定时间范围内的平均放电频率（Hz）。参数：统计起始时间（ms）、统计结束时间（ms）。",
            "神经元群体FiringRate折线图": "展示各神经元spike序列时间分布的统计特征。",
            "成对相关性": "计算并可视化所有选中神经元对之间的皮尔逊相关系数矩阵。参数：统计spike发放率时间窗大小（ms）。",
            "互相关直方图": "分析两个神经元之间的时间关系，揭示它们协同放电的延迟模式。参数：神经元1（格式如1-1）、神经元2（格式如2-3）。",
            "神经元个体FiringRate折线图": "以时间轴展示各神经元发放率随时间的动态变化。",
            "神经元活动模式聚类分析": "使用层次聚类方法分析神经元的活动模式相似性，通过树状图展示神经元之间的功能分组关系。",
            "神经元群体发放率分布分析图": "综合展示神经元发放率的分布特征，包括直方图、累积分布、箱线图和统计摘要。",
            "ISI分析": "分析相邻spike之间的时间间隔（ISI），揭示神经元的规律性放电模式。",
            "STTC": "时间同步spike相关系数（STTC）量化神经元对之间的功能连接强度。",
            "神经元群体活动时空分布热力图": "以热力图形式展示神经元活动的时间窗分布模式。参数：时间窗个数、单个时间窗大小（毫秒）、绘图起始时间（毫秒）、绘图终止时间（毫秒）。",
        }

        # ── central widget ────────────────────────────────────────────────
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        root_vbox = QVBoxLayout(central_widget)
        root_vbox.setSpacing(0)
        root_vbox.setContentsMargins(0, 0, 0, 0)

        # ── notification bar ──────────────────────────────────────────────
        notif_bar = QWidget()
        notif_bar.setFixedHeight(44)
        notif_bar.setStyleSheet("background-color: #fffbeb; border-bottom: 1px solid #fde68a;")
        notif_layout = QHBoxLayout(notif_bar)
        notif_layout.setContentsMargins(20, 0, 20, 0)
        notif_layout.setSpacing(8)

        notif_icon = QLabel("ⓘ")
        notif_icon.setStyleSheet("color: #f59e0b; font-size: 13pt; background: transparent;")
        notif_icon.setFixedWidth(22)

        self.instruction_label = QLabel("请先加载NWB文件，然后完成通道选择进行画图")
        self.instruction_label.setStyleSheet(
            "color: #92400e; font-size: 9pt; background: transparent;"
        )

        notif_layout.addWidget(notif_icon)
        notif_layout.addWidget(self.instruction_label)
        notif_layout.addStretch()
        root_vbox.addWidget(notif_bar)

        # ── content area with splitter ────────────────────────────────────
        content_wrapper = QWidget()
        content_wrapper.setStyleSheet("background-color: #f0f2f5;")
        cw_vbox = QVBoxLayout(content_wrapper)
        cw_vbox.setContentsMargins(20, 16, 20, 16)
        cw_vbox.setSpacing(0)

        from PySide6.QtWidgets import QSplitter
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(8)
        self.splitter.setStyleSheet("QSplitter::handle { background: #e8eaed; }")

        # ── LEFT PANEL ────────────────────────────────────────────────────
        from PySide6.QtWidgets import QFrame, QLineEdit, QComboBox
        left_panel = QFrame()
        left_panel.setStyleSheet("""
            QFrame {
                background-color: #ffffff;
                border-radius: 12px;
                border: 1px solid #e8eaed;
            }
        """)
        self.lp_vbox = QVBoxLayout(left_panel)
        self.lp_vbox.setContentsMargins(20, 20, 20, 20)
        self.lp_vbox.setSpacing(14)

        # header row
        lp_hdr = QHBoxLayout()
        lp_hdr.setSpacing(8)
        accent_bar = QFrame()
        accent_bar.setFixedSize(4, 22)
        accent_bar.setStyleSheet("background-color: #19c5ab; border-radius: 2px; border: none;")
        lp_title = QLabel("Analysis Tools")
        lp_title.setStyleSheet(
            "font-size: 14pt; font-weight: bold; color: #1a2035; border: none; background: transparent;"
        )
        badge = QLabel(f"{len(self.chart_descriptions)} TOOLS AVAILABLE")
        badge.setStyleSheet(
            "font-size: 7pt; font-weight: 600; color: #19c5ab; border: none; background: transparent;"
        )
        badge.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.tools_badge = badge
        lp_hdr.addWidget(accent_bar)
        lp_hdr.addWidget(lp_title)
        lp_hdr.addStretch()
        lp_hdr.addWidget(badge)
        self.lp_vbox.addLayout(lp_hdr)

        # chart type label + combobox（绘图选择）
        combo_lbl = QLabel("选择画图类型")
        combo_lbl.setStyleSheet(
            "font-size: 9pt; color: #5a6478; background: transparent; border: none;"
        )
        self.lp_vbox.addWidget(combo_lbl)

        self.chart_combo = QComboBox()
        for _chart_key in self.chart_descriptions.keys():
            self.chart_combo.addItem(tr(_chart_key), _chart_key)
        self.chart_combo.setFixedHeight(42)
        self.chart_combo.setStyleSheet("""
            QComboBox {
                padding: 0 12px;
                border: 1.5px solid #dde1e7;
                border-radius: 8px;
                background-color: #ffffff;
                font-size: 10pt;
                color: #374151;
            }
            QComboBox:hover {
                border-color: #19c5ab;
                background-color: #fafafa;
            }
            QComboBox:focus {
                border-color: #19c5ab;
                outline: none;
            }
            QComboBox::drop-down {
                border: none;
                width: 28px;
            }
            QComboBox::down-arrow {
                image: url("picture/下拉箭头.png");
                border: none;
                width: 16px;
                height: 16px;
                margin-right: 8px;
            }
            QComboBox QAbstractItemView {
                border: 1px solid #dde1e7;
                background-color: #ffffff;
                selection-background-color: #edfaf8;
                selection-color: #19c5ab;
                border-radius: 4px;
                outline: none;
            }
            QComboBox QAbstractItemView::item {
                padding: 6px 12px;
                font-size: 10pt;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #f0f0f0;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #edfaf8;
                color: #19c5ab;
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
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: none;
            }
        """)
        self.chart_combo.currentIndexChanged.connect(lambda _i: self.on_chart_changed(self.chart_combo.currentData()))
        self.lp_vbox.addWidget(self.chart_combo)

        # description info box（绘图解释框，移到下拉框下面）
        self.info_box = QFrame()
        self.info_box.setMinimumHeight(90)
        self.info_box.setMaximumHeight(120)
        self.info_box.setStyleSheet("""
            QFrame {
                background-color: #f0fafa;
                border: 1px solid #b2e8e0;
                border-radius: 8px;
            }
        """)
        info_vbox = QVBoxLayout(self.info_box)
        info_vbox.setContentsMargins(12, 10, 12, 10)
        self.info_label_desc = QLabel("")
        self.info_label_desc.setStyleSheet(
            "font-size: 9pt; color: #4a5568; background: transparent; border: none;"
        )
        self.info_label_desc.setWordWrap(True)
        self.info_label_desc.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        info_vbox.addWidget(self.info_label_desc)
        self.lp_vbox.addWidget(self.info_box)

        # 参数输入框（2x2网格布局）
        param_grid_layout = QGridLayout()
        param_grid_layout.setSpacing(10)
        # 直方图4个参数的placeholder
        _placeholders = [
            "时间窗个数",
            "单个时间窗大小(ms)",
            "绘图起始时间(ms)",
            "绘图终止时间(ms)",
        ]
        self.param_inputs = []
        for idx, ph in enumerate(_placeholders):
            r, c = divmod(idx, 2)
            edit = QLineEdit()
            edit.setPlaceholderText(ph)
            edit.setFixedHeight(42)
            edit.setStyleSheet("""
                QLineEdit {
                    padding: 0 10px;
                    border: 1.5px solid #dde1e7;
                    border-radius: 8px;
                    background: #ffffff;
                    font-size: 9pt;
                    color: #333;
                }
                QLineEdit:focus { border-color: #19c5ab; }
                QLineEdit::placeholder { color: #b0b8c4; }
            """)
            self.param_inputs.append(edit)
            param_grid_layout.addWidget(edit, r, c)
        self.lp_vbox.addLayout(param_grid_layout)

        self.lp_vbox.addStretch()

        # confirm plot button
        self.confirm_plot_btn = QPushButton("确认画图")
        self.confirm_plot_btn.setFixedHeight(40)
        self.confirm_plot_btn.setFixedWidth(300)
        self.confirm_plot_btn.setEnabled(False)
        self.confirm_plot_btn.setStyleSheet("""
            QPushButton {
                background-color: #19c5ab;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 10pt;
                font-weight: 600;
            }
            QPushButton:hover  { background-color: #15b09a; }
            QPushButton:pressed { background-color: #119e8a; }
            QPushButton:disabled { background-color: #c8d0da; color: #8892a4; }
        """)
        self.confirm_plot_btn.clicked.connect(self.confirm_plot)
        self.lp_vbox.addWidget(self.confirm_plot_btn, alignment=Qt.AlignmentFlag.AlignHCenter)

        # analysis_buttons kept for compatibility (enable_auto_analysis / reset_selection)
        self.analysis_buttons = [self.confirm_plot_btn]

        self.splitter.addWidget(left_panel)

        # ── RIGHT PANEL ───────────────────────────────────────────────────
        right_panel = QFrame()
        right_panel.setStyleSheet("""
            QFrame {
                background-color: #ffffff;
                border-radius: 12px;
                border: 1px solid #e8eaed;
            }
        """)
        rp_vbox = QVBoxLayout(right_panel)
        rp_vbox.setContentsMargins(16, 16, 16, 16)
        rp_vbox.setSpacing(10)

        # right panel header
        rp_hdr = QHBoxLayout()
        rp_hdr.setSpacing(8)

        rp_title_col = QVBoxLayout()
        rp_title_col.setSpacing(2)

        rp_accent = QFrame()
        rp_accent.setFixedSize(4, 22)
        rp_accent.setStyleSheet("background-color: #19c5ab; border-radius: 2px; border: none;")
        rp_title_lbl = QLabel("Electrode Array Grid")
        rp_title_lbl.setStyleSheet(
            "font-size: 13pt; font-weight: bold; color: #1a2035; border: none; background: transparent;"
        )

        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        title_row.addWidget(rp_accent)
        title_row.addWidget(rp_title_lbl)
        title_row.addStretch()

        rp_subtitle = QLabel("Select active electrodes for analysis")
        rp_subtitle.setStyleSheet(
            "font-size: 9pt; color: #8892a4; margin-left: 12px; border: none; background: transparent;"
        )

        rp_title_col.addLayout(title_row)
        rp_title_col.addWidget(rp_subtitle)
        rp_hdr.addLayout(rp_title_col)
        rp_hdr.addStretch()

        # grid size toggle buttons
        _size_btn_style = """
            QPushButton {{
                background: {bg};
                color: {fg};
                border: 1.5px solid {bd};
                border-radius: 6px;
                font-size: 9pt;
                font-weight: 500;
                padding: 4px 10px;
            }}
            QPushButton:hover {{ background: #e8eaed; }}
        """
        self.btn_32x32 = QPushButton("32 × 32")
        self.btn_32x32.setFixedSize(80, 30)
        self.btn_32x32.setStyleSheet(
            _size_btn_style.format(bg="#f5f6f8", fg="#4a5568", bd="#dde1e7")
        )
        self.btn_32x32.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.btn_16x16 = QPushButton("16 × 16")
        self.btn_16x16.setFixedSize(72, 30)
        self.btn_16x16.setStyleSheet(
            _size_btn_style.format(bg="#1a2035", fg="#ffffff", bd="#1a2035")
        )
        self.btn_16x16.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        rp_hdr.addWidget(self.btn_32x32)
        rp_hdr.addWidget(self.btn_16x16)
        rp_vbox.addLayout(rp_hdr)

        # grid container
        self.grid_container = QWidget()
        self.grid_container.setStyleSheet("background: #f8f9fa; border-radius: 8px; border: none;")
        grid_layout = QVBoxLayout(self.grid_container)
        grid_layout.setContentsMargins(0, 0, 0, 0)

        self.current_grid_size = 16
        self.grid_container_widget = ScrollableGridContainer(self.current_grid_size)
        self.grid_buttons_layout = self.grid_container_widget.get_grid_layout()
        self.grid_container_widget.content_widget.setUpdatesEnabled(False)
        self.buttons = []

        for i in range(self.current_grid_size):
            row_buttons = []
            for j in range(self.current_grid_size):
                button = GridButton(i+1, j+1, self.current_grid_size)
                button.set_channel_enabled(False)
                self.grid_buttons_layout.addWidget(button, i, j)
                row_buttons.append(button)
            self.buttons.append(row_buttons)

        self.grid_container_widget.content_widget.setUpdatesEnabled(True)
        self.grid_container_widget.content_widget.update()
        grid_layout.addWidget(self.grid_container_widget)
        rp_vbox.addWidget(self.grid_container)

        # bottom buttons (2 rows × 3 cols)
        btns_grid = QGridLayout()
        btns_grid.setSpacing(10)

        _dark_btn = """
            QPushButton {
                background-color: #1a2035; color: white; border: none;
                border-radius: 10px; font-size: 10pt; font-weight: 600; padding: 10px 8px;
            }
            QPushButton:hover { background-color: #252b3b; }
            QPushButton:pressed { background-color: #111622; }
        """
        _light_btn = """
            QPushButton {
                background-color: #f5f6f8; color: #4a5568;
                border: 1.5px solid #dde1e7;
                border-radius: 10px; font-size: 10pt; font-weight: 500; padding: 10px 8px;
            }
            QPushButton:hover { background-color: #e8eaed; }
            QPushButton:pressed { background-color: #dde1e7; }
        """
        _teal_btn = """
            QPushButton {
                background-color: #19c5ab; color: white; border: none;
                border-radius: 10px; font-size: 10pt; font-weight: 600; padding: 10px 8px;
            }
            QPushButton:hover { background-color: #15b09a; }
            QPushButton:pressed { background-color: #119e8a; }
        """
        _orange_btn = """
            QPushButton {
                background-color: #f59e0b; color: white; border: none;
                border-radius: 10px; font-size: 10pt; font-weight: 600; padding: 10px 8px;
            }
            QPushButton:hover { background-color: #d97706; }
            QPushButton:pressed { background-color: #b45309; }
        """

        select_all_button = QPushButton("⊞  Select All")
        select_all_button.setStyleSheet(_dark_btn)
        select_all_button.clicked.connect(self.select_all_channels)
        btns_grid.addWidget(select_all_button, 0, 0)

        deselect_all_button = QPushButton("⊘  Deselect All")
        deselect_all_button.setStyleSheet(_light_btn)
        deselect_all_button.clicked.connect(self.deselect_all_channels)
        btns_grid.addWidget(deselect_all_button, 0, 1)

        self.toggle_grid_button = QPushButton("✕  Switch 32×32")
        self.toggle_grid_button.setStyleSheet(_light_btn)
        self.toggle_grid_button.clicked.connect(self.toggle_grid_size)
        btns_grid.addWidget(self.toggle_grid_button, 0, 2)

        finish_button = QPushButton("✓  Finish Selection")
        finish_button.setStyleSheet(_teal_btn)
        finish_button.clicked.connect(self.finish_selection)
        btns_grid.addWidget(finish_button, 1, 0)

        reset_button = QPushButton("⟳  Reset Selection")
        reset_button.setStyleSheet(_orange_btn)
        reset_button.clicked.connect(self.reset_selection)
        btns_grid.addWidget(reset_button, 1, 1)

        load_nwb_button = QPushButton("↓  Load New NWB File")
        load_nwb_button.setStyleSheet(_light_btn)
        load_nwb_button.clicked.connect(self.load_nwb_file)
        btns_grid.addWidget(load_nwb_button, 1, 2)

        # 通道显示范围开关：默认显示所有有 unit 的通道，勾选后只留 good 通道
        self.good_only_checkbox = QCheckBox(tr("Only good channels"))
        self.good_only_checkbox.setChecked(False)
        self.good_only_checkbox.setToolTip(
            tr("Unchecked: all channels with units. Checked: only good channels.")
        )
        self.good_only_checkbox.setStyleSheet(
            "QCheckBox { font-size: 10pt; color: #334155; padding: 2px 2px; }"
        )
        self.good_only_checkbox.stateChanged.connect(self.on_good_only_toggled)
        btns_grid.addWidget(self.good_only_checkbox, 2, 0, 1, 3)

        rp_vbox.addLayout(btns_grid)

        self.splitter.addWidget(right_panel)
        self.splitter.setSizes([400, 680])

        cw_vbox.addWidget(self.splitter)
        root_vbox.addWidget(content_wrapper)

        # initialise combobox description
        self.on_chart_changed(self.chart_combo.currentData())

        # 添加框选功能相关变量
        self.is_selecting = False
        self.start_pos = None
        self.end_pos = None
        self.rubber_band = None
        
        # 为网格容器添加鼠标事件
        self.grid_container_widget.content_widget.setMouseTracking(True)
        
        # 保存原始事件处理函数
        original_mouse_press = self.grid_container_widget.content_widget.mousePressEvent
        original_mouse_move = self.grid_container_widget.content_widget.mouseMoveEvent
        original_mouse_release = self.grid_container_widget.content_widget.mouseReleaseEvent
        
        def custom_mouse_press(event):
            if event.button() == Qt.MouseButton.LeftButton:
                # 检查点击位置是否在按钮上
                pos = event.position().toPoint()
                widget_at_pos = self.grid_container_widget.content_widget.childAt(pos)
                
                if widget_at_pos is None:  # 点击在空白区域，启动框选
                    self.is_selecting = True
                    self.start_pos = pos
                    self.end_pos = self.start_pos
                    
                    # 创建橡皮筋选择框
                    from PySide6.QtWidgets import QRubberBand
                    if not self.rubber_band:
                        self.rubber_band = QRubberBand(QRubberBand.Shape.Rectangle, self.grid_container_widget.content_widget)
                    self.rubber_band.setGeometry(QRect(self.start_pos, QSize()))
                    self.rubber_band.show()
                else:
                    # 如果点击在按钮上，执行正常按钮点击行为
                    if original_mouse_press:
                        original_mouse_press(event)
            else:
                if original_mouse_press:
                    original_mouse_press(event)

        def custom_mouse_move(event):
            if self.is_selecting and self.rubber_band:
                self.end_pos = event.position().toPoint()
                
                # 计算选择框的矩形区域
                rect = QRect(self.start_pos, self.end_pos).normalized()
                self.rubber_band.setGeometry(rect)
            else:
                if original_mouse_move:
                    original_mouse_move(event)

        def custom_mouse_release(event):
            if event.button() == Qt.MouseButton.LeftButton and self.is_selecting:
                self.is_selecting = False
                if self.rubber_band:
                    self.rubber_band.hide()
                    
                # 最终选择框内的按钮
                if self.end_pos:
                    rect = QRect(self.start_pos, self.end_pos).normalized()
                    self.select_buttons_in_area(rect)
                    
                self.end_pos = None
            else:
                if original_mouse_release:
                    original_mouse_release(event)

        # 设置自定义事件处理函数
        self.grid_container_widget.content_widget.mousePressEvent = custom_mouse_press
        self.grid_container_widget.content_widget.mouseMoveEvent = custom_mouse_move
        self.grid_container_widget.content_widget.mouseReleaseEvent = custom_mouse_release

    def on_chart_changed(self, text: str):
        """Update the description info box when the combo selection changes."""
        desc = self.chart_descriptions.get(text, "")
        self.info_label_desc.setText(tr(desc))

        # 直方图placeholder文本（4个参数）
        hist_placeholders = [tr(_ph) if _ph else "" for _ph in [
            "时间窗个数",
            "单个时间窗大小(s)",
            "绘图起始时间(s)",
            "绘图终止时间(s)",
        ]]
        # 神经元个体FiringRate柱状图placeholder文本（2个参数）
        firing_rate_placeholders = [tr(_ph) if _ph else "" for _ph in [
            "统计起始时间(s)",
            "统计结束时间(s)",
            "",
            "",
        ]]
        # 成对相关性placeholder文本（1个参数）
        pairwise_corr_placeholders = [tr(_ph) if _ph else "" for _ph in [
            "统计spike发放率时间窗大小(s)",
            "",
            "",
            "",
        ]]
        # 互相关placeholder文本（2个参数）
        cross_corr_placeholders = [tr(_ph) if _ph else "" for _ph in [
            "神经元1(格式如1-1)",
            "神经元2(格式如2-3)",
            "",
            "",
        ]]
        # 神经元个体FiringRate折线图placeholder文本（1个参数）
        unit_firing_rate_placeholders = [tr(_ph) if _ph else "" for _ph in [
            "选择神经元(格式如1-1、4-3、5-5，用顿号或逗号分隔)",
            "",
            "",
            "",
        ]]
        # 其他图表placeholder文本
        other_placeholders = [tr(_ph) if _ph else "" for _ph in [
            "Average spike frequency",
            "Statistical distribution analysis",
            "Average spike frequency",
            "Statistical distribution analysis",
        ]]

        # 根据选择的图表类型设置placeholder并显示/隐藏
        if text == "神经元群体活动时空分布热力图":
            # 显示直方图4个参数
            for i, edit in enumerate(self.param_inputs):
                edit.setVisible(True)
                edit.setPlaceholderText(hist_placeholders[i])
                edit.setText("")
        elif text == "神经元个体FiringRate柱状图":
            # 显示神经元个体FiringRate柱状图2个参数，隐藏其他2个
            for i, edit in enumerate(self.param_inputs):
                if i < 2:
                    edit.setVisible(True)
                    edit.setPlaceholderText(firing_rate_placeholders[i])
                    edit.setText("")
                else:
                    edit.setVisible(False)
                    edit.setText("")
        elif text == "成对相关性":
            # 显示成对相关性1个参数，隐藏其他3个
            for i, edit in enumerate(self.param_inputs):
                if i < 1:
                    edit.setVisible(True)
                    edit.setPlaceholderText(pairwise_corr_placeholders[i])
                    edit.setText("")
                else:
                    edit.setVisible(False)
                    edit.setText("")
        elif text == "互相关直方图":
            # 显示互相关直方图2个参数，隐藏其他2个
            for i, edit in enumerate(self.param_inputs):
                if i < 2:
                    edit.setVisible(True)
                    edit.setPlaceholderText(cross_corr_placeholders[i])
                    edit.setText("")
                else:
                    edit.setVisible(False)
                    edit.setText("")
        elif text == "Raster Plot":
            # Raster Plot不需要参数框，全部隐藏
            for edit in self.param_inputs:
                edit.setVisible(False)
        elif text == "神经元群体FiringRate折线图":
            # 神经元群体FiringRate折线图不需要参数框，全部隐藏
            for edit in self.param_inputs:
                edit.setVisible(False)
        elif text == "神经元群体发放率分布分析图":
            # 神经元群体发放率分布分析图不需要参数框，全部隐藏
            for edit in self.param_inputs:
                edit.setVisible(False)
        elif text == "ISI分析":
            # ISI分析显示1个参数（神经元选择），隐藏其他3个
            for i, edit in enumerate(self.param_inputs):
                if i < 1:
                    edit.setVisible(True)
                    edit.setPlaceholderText(tr("神经元序号(格式如1-1)"))
                    edit.setText("")
                else:
                    edit.setVisible(False)
                    edit.setText("")
        elif text == "STTC":
            # STTC不需要参数框，全部隐藏
            for edit in self.param_inputs:
                edit.setVisible(False)
        elif text == "神经元个体FiringRate折线图":
            # 神经元个体FiringRate折线图显示1个参数，隐藏其他3个
            for i, edit in enumerate(self.param_inputs):
                if i < 1:
                    edit.setVisible(True)
                    edit.setPlaceholderText(unit_firing_rate_placeholders[i])
                    edit.setText("")
                else:
                    edit.setVisible(False)
                    edit.setText("")
        elif text == "神经元活动模式聚类分析":
            # 神经元活动模式聚类分析显示1个参数（bin_size），隐藏其他3个
            for i, edit in enumerate(self.param_inputs):
                if i < 1:
                    edit.setVisible(True)
                    edit.setPlaceholderText(tr("层次聚类算法时间箱大小(s)"))
                    edit.setText("")  # 不设置默认值，使用placeholder
                else:
                    edit.setVisible(False)
                    edit.setText("")
        else:
            # 其他图表，显示全部4个框，恢复placeholder
            for i, edit in enumerate(self.param_inputs):
                edit.setVisible(True)
                edit.setPlaceholderText(other_placeholders[i])
                edit.setText("")

    def confirm_plot(self):
        """Dispatch to the correct plot method based on the current combo selection."""
        dispatch = {
            "Raster Plot": self.plot_raster,
            "神经元个体FiringRate柱状图": self.plot_mean_firing_rates,
            "神经元群体FiringRate折线图": self.plot_spike_train_distribution,
            "成对相关性": self.plot_pairwise_correlation,
            "互相关直方图": self.plot_cross_correlation,
            "神经元个体FiringRate折线图": self.plot_firing_rate_time_series,
            "神经元活动模式聚类分析": self.plot_activity_pattern_clustering,
            "神经元群体发放率分布分析图": self.plot_firing_rate_distribution,
            "ISI分析": self.plot_interspike_interval,
            "STTC": self.plot_sttc,
            "神经元群体活动时空分布热力图": self.plot_histogram,
        }
        chart_name = self.chart_combo.currentData()
        func = dispatch.get(chart_name)
        if func:
            func()

    def _update_grid_size_buttons(self, size: int):
        """Update the 16×16 / 32×32 indicator button styles to reflect active grid size."""
        _active = "background: #1a2035; color: #ffffff; border: 1px solid #1a2035;"
        _inactive = "background: #f5f6f8; color: #4a5568; border: 1px solid #dde1e7;"
        _base = """
            QPushButton {{
                border-radius: 6px;
                font-size: 9pt;
                font-weight: 600;
                {style}
            }}
            QPushButton:hover {{ background: #e8eaed; }}
        """
        if size == 32:
            self.btn_32x32.setStyleSheet(_base.format(style=_active))
            self.btn_16x16.setStyleSheet(_base.format(style=_inactive))
        else:
            self.btn_16x16.setStyleSheet(_base.format(style=_active))
            self.btn_32x32.setStyleSheet(_base.format(style=_inactive))

    def _switch_grid_size_ui(self, size: int):
        """Switch the channel grid between 16×16 and 32×32 and update button styles."""
        self._update_grid_size_buttons(size)
        if size == 32:
            self.grid_container_widget.switch_grid_size(32)
        else:
            self.grid_container_widget.switch_grid_size(16)

    def select_buttons_in_area(self, rect):
        """选择在选择框内的按钮（以按钮中心是否落入框内为准）"""
        for i in range(self.current_grid_size):
            for j in range(self.current_grid_size):
                if i < len(self.buttons) and j < len(self.buttons[0]):
                    button = self.buttons[i][j]
                    if button.is_enabled:  # 只选择启用的按钮
                        # 获取按钮相对于滚动区域内容窗口的位置
                        # 使用按钮的geometry而不是pos，以获得更准确的位置
                        button_global_pos = self.grid_container_widget.content_widget.mapFrom(self.grid_buttons_layout.parentWidget(), button.pos())
                        button_rect = QRect(button_global_pos, button.size())
                        
                        # 检查按钮中心是否在选择区域内
                        if rect.contains(button_rect.center()):
                            # 选中按钮（如果尚未选中）
                            if not button.is_selected:
                                button.toggle_selection()

    def load_nwb_file(self):
        """加载NWB文件并设置good通道"""
        file_path, _ = QFileDialog.getOpenFileName(self, tr("Open NWB File"), "", tr("NWB Files (*.nwb)"))
        if not file_path:
            return

        try:
            # 读取NWB文件中的所有通道信息，以确定需要的网格大小
            from pynwb import NWBHDF5IO
            with NWBHDF5IO(file_path, mode="r") as io:
                nwbfile = io.read()
                
                # 获取通道信息来确定网格大小
                max_channel_id = 0
                if hasattr(nwbfile, 'units') and nwbfile.units is not None:
                    # 查找通道列
                    channel_column = None
                    for col_name in nwbfile.units.colnames:
                        if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                            channel_column = col_name
                            break
                    
                    if channel_column is not None:
                        channels = list(nwbfile.units[channel_column][:])
                        for ch in channels:
                            try:
                                ch_int = int(ch) + 1
                                max_channel_id = max(max_channel_id, ch_int)
                            except (ValueError, TypeError):
                                pass
                    else:
                        # 如果没有明确的通道列，使用索引
                        max_channel_id = len(nwbfile.units)
                
            # 根据最大通道ID确定网格大小
            required_grid_size = self.determine_grid_size(max_channel_id)
            
            # 如果需要的网格大小与当前不同，则重新创建网格
            if required_grid_size != self.current_grid_size:
                self.recreate_grid(required_grid_size)

            # 检查是否为merged_data
            self.check_if_merged_data(file_path)

            # 读取 NWB 中的可用通道与 good 通道
            available_channels, good_channels = self.read_channel_sets_from_nwb(file_path)
            self.available_channels = available_channels
            self.good_channel_set = good_channels

            # 重置所有按钮状态
            self.reset_selection()

            # 按当前 good-only 开关决定放开哪些通道，good 通道用高亮色区分
            enabled_channels = self.refresh_channel_grid()

            # 更新提示信息
            if self.is_merged_data:
                self.instruction_label.setText(tr("Loaded merged NWB file. {} channels with units ({} good). Found {} time segments.").format(len(enabled_channels), len(good_channels), len(self.segment_info)))
            else:
                self.instruction_label.setText(tr("Loaded NWB file. {} channels with units ({} good).").format(len(enabled_channels), len(good_channels)))
            
            # 保存当前NWB文件路径
            self.nwb_file_path = file_path
            
            # 根据当前选择的图表类型更新UI状态
            current_chart = self.chart_combo.currentData()
            self.on_chart_changed(current_chart)

        except Exception as e:
            self.instruction_label.setText(tr("Error loading NWB file: {}").format(str(e)))

    def determine_grid_size(self, max_channel_id):
        """根据最大通道ID确定网格大小"""
        # 如果最大通道ID大于256，则使用32x32网格，否则使用16x16网格
        if max_channel_id > 256:
            return 32
        else:
            return 16

    def check_if_merged_data(self, file_path):
        """检查是否为merged_data，并加载时间段信息"""
        # 检查文件路径是否包含merged_data
        if 'merged_data' in file_path.replace('\\', '/').replace('/', os.sep):
            self.is_merged_data = True
            
            # 构造DATA_information.txt的路径
            # 假设文件结构为: merged_data/DATA_information.txt
            parent_dir = os.path.dirname(os.path.dirname(file_path))  # 获取output的父目录
            txt_file_path = os.path.join(parent_dir, "DATA_information.txt")
            
            if os.path.exists(txt_file_path):
                self.segment_info = self.parse_segment_info_from_txt(txt_file_path)
                print(f"找到时间段信息，共{len(self.segment_info)}个时间段")
            else:
                print(f"警告: 未找到DATA_information.txt文件在路径: {txt_file_path}")
                self.segment_info = []
        else:
            self.is_merged_data = False
            self.segment_info = []

    def load_nwb_file_auto(self, file_path):
        """自动加载NWB文件并设置good通道"""
        try:
            # 读取NWB文件中的所有通道信息，以确定需要的网格大小
            from pynwb import NWBHDF5IO
            with NWBHDF5IO(file_path, mode="r") as io:
                nwbfile = io.read()
                
                # 获取通道信息来确定网格大小
                max_channel_id = 0
                if hasattr(nwbfile, 'units') and nwbfile.units is not None:
                    # 查找通道列
                    channel_column = None
                    for col_name in nwbfile.units.colnames:
                        if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                            channel_column = col_name
                            break
                    
                    if channel_column is not None:
                        channels = list(nwbfile.units[channel_column][:])
                        for ch in channels:
                            try:
                                ch_int = int(ch) + 1
                                max_channel_id = max(max_channel_id, ch_int)
                            except (ValueError, TypeError):
                                pass
                    else:
                        # 如果没有明确的通道列，使用索引
                        max_channel_id = len(nwbfile.units)
                
            # 根据最大通道ID确定网格大小
            required_grid_size = self.determine_grid_size(max_channel_id)
            
            # 如果需要的网格大小与当前不同，则重新创建网格
            if required_grid_size != self.current_grid_size:
                self.recreate_grid(required_grid_size)

            # 检查是否为merged_data
            self.check_if_merged_data(file_path)

            # 读取 NWB 中的可用通道与 good 通道
            available_channels, good_channels = self.read_channel_sets_from_nwb(file_path)
            self.available_channels = available_channels
            self.good_channel_set = good_channels

            # 重置所有按钮状态
            self.reset_selection()

            # 按当前 good-only 开关决定放开哪些通道，good 通道用高亮色区分
            enabled_channels = self.refresh_channel_grid()

            # 更新提示信息
            if self.is_merged_data:
                self.instruction_label.setText(tr("自动加载合并NWB文件成功，启用 {} 个通道（其中 {} 个 good）。找到 {} 个时间段。请完成通道选择进行画图。").format(len(enabled_channels), len(good_channels), len(self.segment_info)))
            else:
                self.instruction_label.setText(tr("自动加载NWB文件成功，启用 {} 个通道（其中 {} 个 good）。请完成通道选择进行画图。").format(len(enabled_channels), len(good_channels)))
            
            # 保存当前NWB文件路径
            self.nwb_file_path = file_path
            
            # 根据当前选择的图表类型更新UI状态
            current_chart = self.chart_combo.currentData()
            self.on_chart_changed(current_chart)

        except Exception as e:
            self.instruction_label.setText(tr("自动加载NWB文件失败: {}").format(str(e)))

    def _filtered_channels(self, available_channels, good_channels):
        """按当前 good-only 开关决定哪些通道允许被选中。

        勾选且确实存在 good 通道时只返回 good 通道；若一个 good 都没有，
        则退回全部可用通道，避免把整张网格清空后无从下手。
        """
        available_channels = list(available_channels or [])
        if not getattr(self, 'good_only', False) or not available_channels:
            return available_channels
        good_set = set(good_channels or [])
        only_good = [ch for ch in available_channels if ch in good_set]
        return only_good if only_good else available_channels

    def refresh_channel_grid(self):
        """按当前开关状态刷新网格，返回本次实际放开的通道列表。"""
        available_channels = list(getattr(self, 'available_channels', []) or [])
        good_channels = set(getattr(self, 'good_channel_set', set()) or set())
        targets = self._filtered_channels(available_channels, good_channels)
        self._apply_channel_states(targets, good_channels)
        return targets

    def on_good_only_toggled(self, *_args):
        """good-only 开关切换：只改变可选范围，good 高亮始终保留。"""
        if getattr(self, 'good_only_checkbox', None) is not None:
            self.good_only = self.good_only_checkbox.isChecked()

        available_channels = list(getattr(self, 'available_channels', []) or [])
        if not available_channels:
            return

        targets = self.refresh_channel_grid()
        good_count = len([ch for ch in available_channels if ch in set(self.good_channel_set)])

        if self.good_only and good_count == 0:
            self.instruction_label.setText(
                tr("No channel is labelled 'good' in this file; showing all {} channels with units.").format(len(available_channels))
            )
        elif self.good_only:
            self.instruction_label.setText(
                tr("Showing only good channels: {} of {} channels with units.").format(len(targets), len(available_channels))
            )
        else:
            self.instruction_label.setText(
                tr("Showing all {} channels with units ({} good).").format(len(targets), good_count)
            )
        self.instruction_label.setVisible(True)

    def _apply_channel_states(self, available_channels, good_channels):
        """按可用通道列表与 good 通道集合刷新网格按钮的可用性与配色。

        可用（有 unit 落在该通道上）→ 蓝灰底；
        其中质量标签为 good → 琥珀底；
        完全没有 unit 的通道 → 灰底不可点。
        """
        available_set = set(available_channels or [])
        good_set = set(good_channels or [])

        for i in range(self.current_grid_size):
            if i >= len(self.buttons):
                continue
            for j in range(self.current_grid_size):
                if j >= len(self.buttons[i]):
                    continue
                channel_number = i * self.current_grid_size + j + 1
                button = self.buttons[i][j]
                button.set_channel_enabled(channel_number in available_set)
                button.set_channel_good(channel_number in good_set)

    def read_channel_sets_from_nwb(self, file_path):
        """
        从 NWB 文件读取通道信息。

        返回 (available_channels, good_channels)：
          available_channels: 有 unit 落在其上的所有通道号（1-based，与网格按钮编号一致）
          good_channels:      其中 quality/KSLabel 标为 'good' 的通道号集合

        历史背景：旧实现把"可用通道"等同于"good 通道"，于是一份只被 Kilosort
        判出 1 个 good 的排序结果，会让另外一百多个 mua 单元所在的通道全部变灰。
        现在可用性与质量标签解耦——能否选择只看有没有 unit，good 只用来高亮配色。
        """
        from pynwb import NWBHDF5IO  # 局部导入，避免模块启动时导入失败

        max_ch = 1024 if self.current_grid_size == 32 else 256
        all_channels = list(range(1, max_ch + 1))

        try:
            with NWBHDF5IO(file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    return all_channels, set()
                units = nwbfile.units
                if len(units) == 0:
                    return all_channels, set()

                columns = list(units.colnames)
                # 优先取精确的 'ch'，避免被 'channel_group' 之类的列名误匹配
                channel_column = 'ch' if 'ch' in columns else None
                if channel_column is None:
                    for col_name in columns:
                        low = col_name.lower()
                        if 'channel' in low or low == 'ch':
                            channel_column = col_name
                            break

                quality_column = None
                for col_name in columns:
                    low = col_name.lower()
                    if 'quality' in low or 'kslabel' in low:
                        quality_column = col_name
                        break

                if channel_column is not None:
                    raw_channels = list(units[channel_column][:])
                else:
                    raw_channels = list(range(len(units)))

                qualities = list(units[quality_column][:]) if quality_column else []

            available = []
            good = set()
            for idx, raw_ch in enumerate(raw_channels):
                try:
                    # NWB 里 ch 是 0-based，网格按钮编号是 1-based
                    channel_number = int(raw_ch) + 1
                except (TypeError, ValueError):
                    continue
                if not 1 <= channel_number <= max_ch:
                    continue
                if channel_number not in available:
                    available.append(channel_number)
                if idx < len(qualities):
                    label = qualities[idx]
                    if isinstance(label, bytes):
                        label = label.decode('utf-8', 'ignore')
                    if str(label).strip().lower() == 'good':
                        good.add(channel_number)

        except Exception as e:
            print(f"[WARN] 读取 NWB 通道信息失败，回退为全部通道: {e}")
            return all_channels, set()

        if not available:
            return all_channels, good
        return sorted(available), good

    def read_good_channels_from_nwb(self, file_path):
        """兼容旧接口：返回可用通道列表（现在等同于所有有 unit 的通道）。"""
        return self.read_channel_sets_from_nwb(file_path)[0]


    def get_nwb_file_duration_ms(self, file_path):
        """从NWB文件中获取spike数据的实际时长（毫秒）"""
        from pynwb import NWBHDF5IO
        try:
            with NWBHDF5IO(file_path, mode="r") as io:
                nwbfile = io.read()
                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    return None
                # 收集所有spike时间，找出最大范围
                all_spike_times = []
                units = nwbfile.units
                # 查找spike时间列
                spike_col = None
                for col_name in units.colnames:
                    if 'spike' in col_name.lower() and 'time' in col_name.lower():
                        spike_col = col_name
                        break
                if spike_col is None:
                    return None
                # 遍历所有unit收集spike时间
                for i in range(len(units)):
                    spike_times = units[spike_col][i]
                    if len(spike_times) > 0:
                        all_spike_times.append(np.min(spike_times))
                        all_spike_times.append(np.max(spike_times))
                if not all_spike_times:
                    return None
                duration_s = np.max(all_spike_times) - np.min(all_spike_times)
                return duration_s * 1000.0  # 转换为毫秒
        except Exception:
            return None

    def parse_segment_info_from_txt(self, txt_file_path):
        """从DATA_information.txt文件中解析时间段信息"""
        segment_info = []
        try:
            with open(txt_file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # 寻找 '# index | label | time(ms)' 行
            header_found = False
            for i, line in enumerate(lines):
                if '# index | label | time(ms)' in line:
                    header_found = True
                    # 解析接下来的数据行
                    for j in range(i+1, len(lines)):
                        data_line = lines[j].strip()
                        # 跳过分隔线和注释
                        if data_line.startswith('-') or data_line.startswith('#'):
                            continue
                        # 检查是否是数据行（包含 | 作为分隔符）
                        if '|' in data_line:
                            parts = [part.strip() for part in data_line.split('|')]
                            if len(parts) >= 3:
                                try:
                                    # 提取时间信息，例如: order—1 | 1 | 74000.00
                                    # 或者: 1 | label | 74000.00 | source_path
                                    # 根据实际格式进行解析
                                    if 'order—' in parts[0]:  # 检查是否是 order— 格式
                                        # 格式: order—1 | 1 | 74000.00
                                        time_val = float(parts[2])
                                    else:
                                        # 格式: 1 | label | 74000.00
                                        time_val = float(parts[2])
                                    
                                    segment_info.append(time_val)
                                except (ValueError, IndexError):
                                    continue
                    break
            
            if not header_found:
                print(f"警告: 未找到 '# index | label | time(ms)' 标头在 {txt_file_path}")
                return []
        except FileNotFoundError:
            print(f"错误: 无法找到文件 {txt_file_path}")
            return []
        except Exception as e:
            print(f"解析时间段信息时发生错误: {str(e)}")
            return []
        
        # 将累积时间转换为时间段
        # 例如: [74000.00, 148000.00] -> [(0, 74000.00), (74000.00, 148000.00)]
        if not segment_info:
            return []
        
        time_segments = []
        prev_time = 0.0
        for curr_time in segment_info:
            time_segments.append((prev_time, curr_time))
            prev_time = curr_time
        
        return time_segments

    def finish_selection(self):
        """完成选择后隐藏提示信息，并将未选中的通道设为不可选"""
        # 检查是否已加载NWB文件
        if not hasattr(self, 'nwb_file_path') or not self.nwb_file_path or not os.path.exists(self.nwb_file_path):
            show_warning(self, "No NWB File Loaded", "Please load an NWB file first using 'Load NWB File' button.")
            return

        # 获取选中的通道
        self.selected_channels = []
        for i in range(self.current_grid_size):
            for j in range(self.current_grid_size):
                if i < len(self.buttons) and j < len(self.buttons[0]):
                    button = self.buttons[i][j]
                    if button.is_selected:
                        # 计算通道编号 (1-256 for 16x16, 1-1024 for 32x32)
                        channel_number = i * self.current_grid_size + j + 1
                        self.selected_channels.append(channel_number)

        if not self.selected_channels:
            show_warning(self, "No Channels Selected", "Please select at least one channel before finishing selection.")
            return

        # 计算选中通道的总时长
        try:
            from pynwb import NWBHDF5IO
            
            total_duration = 0.0
            max_channel_duration = 0.0
            channel_count = 0
            
            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()
                
                if hasattr(nwbfile, 'units') and nwbfile.units is not None:
                    units = nwbfile.units
                    
                    # 查找列名
                    spike_col = None
                    channel_col = None
                    for col_name in units.colnames:
                        if 'spike' in col_name.lower() and 'time' in col_name.lower():
                            spike_col = col_name
                        if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                            channel_col = col_name
                    
                    if spike_col is not None:
                        # 遍历所有unit，计算选中通道的时长
                        n_units = len(units)
                        for i in range(n_units):
                            # 获取该unit的通道号
                            if channel_col is not None:
                                unit_channel = int(units[channel_col][i]) + 1
                            else:
                                unit_channel = i + 1
                            
                            # 只处理选中的通道
                            if unit_channel not in self.selected_channels:
                                continue
                            
                            # 获取spike时间
                            spike_times = units[spike_col][i]
                            
                            if len(spike_times) > 0:
                                spike_times_np = np.array(spike_times)
                                if len(spike_times_np) > 0:
                                    # 计算该通道的时长（最大spike时间 - 最小spike时间）
                                    channel_duration = float(np.max(spike_times_np) - np.min(spike_times_np))
                                    total_duration += channel_duration
                                    # 更新最大通道时长
                                    if channel_duration > max_channel_duration:
                                        max_channel_duration = channel_duration
                                    channel_count += 1
            
            # 更新提示栏文本
            if channel_count > 0:
                avg_duration = total_duration / channel_count
                self.instruction_label.setText(
                    tr("已选择 {} 个通道 | 单个通道平均时长: {}s | 单个通道最大时长: {}s").format(
                        len(self.selected_channels),
                        f"{avg_duration:.2f}",
                        f"{max_channel_duration:.2f}",
                    )
                )
            else:
                self.instruction_label.setText(tr("已选择 {} 个通道").format(len(self.selected_channels)))
        
        except Exception as e:
            # 如果计算失败，仍然显示选择的通道数
            print(f"计算通道时长时出错: {e}")
            self.instruction_label.setText(tr("已选择 {} 个通道").format(len(self.selected_channels)))

        self.instruction_label.setVisible(True)

        # 将未选中的按钮设为不可选
        for row in self.buttons:
            for button in row:
                if not button.is_selected and button.is_enabled:
                    button.setEnabled(False)
                    # 更新未选中按钮的样式，使其看起来不可用
                    button.setStyleSheet("""
                        QPushButton {
                            background-color: #dddddd;
                            border: 1px solid #bbbbbb;
                            border-radius: 4px;
                            font-size: 9pt;
                            color: #aaaaaa;
                            font-weight: bold;
                            text-align: center;
                            padding: 0px;
                            margin: 0px;
                        }
                    """)

        # 启用分析按钮
        self.enable_auto_analysis()

    def reset_selection(self):
        """重置所有选择并恢复提示信息，恢复所有按钮的可选状态"""
        available_channels = list(getattr(self, 'available_channels', []) or [])
        good_channels = set(getattr(self, 'good_channel_set', set()) or set())

        has_nwb = bool(
            getattr(self, 'nwb_file_path', None)
            and os.path.exists(self.nwb_file_path)
        )

        # 缓存缺失但当前已有 NWB 文件时，补读一次
        if not available_channels and has_nwb:
            try:
                available_channels, good_channels = self.read_channel_sets_from_nwb(self.nwb_file_path)
                self.available_channels = available_channels
                self.good_channel_set = good_channels
            except Exception:
                available_channels, good_channels = [], set()

        targets = self._filtered_channels(available_channels, good_channels)

        # 取消所有按钮的选中状态
        for i in range(self.current_grid_size):
            for j in range(self.current_grid_size):
                if i < len(self.buttons) and j < len(self.buttons[0]):
                    button = self.buttons[i][j]
                    button.is_selected = False
                    button.setText("")
                    if not targets:
                        # 未加载 NWB 或读取失败：全部禁用
                        button.set_channel_enabled(False)
                        button.set_channel_good(False)
                    else:
                        channel_number = i * self.current_grid_size + j + 1
                        button.set_channel_enabled(channel_number in targets)
                        button.set_channel_good(channel_number in good_channels)

        # 禁用分析按钮
        for button in self.analysis_buttons:
            button.setEnabled(False)

        # 清空选中的通道
        self.selected_channels = []

        # 恢复提示信息
        self.instruction_label.setVisible(True)
        if not hasattr(self, 'nwb_file_path') or not self.nwb_file_path or not os.path.exists(self.nwb_file_path):
            self.instruction_label.setText(tr("Please load an NWB file first using 'Load NWB File' button"))
        else:
            self.instruction_label.setText(tr("Please select channels on the right grid before clicking analysis tools"))

    def centerOnScreen(self):
        """将窗口居中显示在屏幕中央"""
        # 获取屏幕几何信息
        screen = QApplication.primaryScreen()
        screen_geometry = screen.availableGeometry()

        # 计算窗口位置使其居中
        window_width = self.width()
        window_height = self.height()
        x = (screen_geometry.width() - window_width) // 2
        y = (screen_geometry.height() - window_height) // 2

        # 移动窗口到计算出的位置
        self.move(x, y)

    def select_all_channels(self):
        """全选所有启用的通道"""
        for i in range(self.current_grid_size):
            for j in range(self.current_grid_size):
                if i < len(self.buttons) and j < len(self.buttons[0]):
                    button = self.buttons[i][j]
                    # 只选择启用的按钮（有 unit 的通道）
                    if button.is_enabled and not button.is_selected:
                        button.toggle_selection()

    def deselect_all_channels(self):
        """取消全选所有通道"""
        for i in range(self.current_grid_size):
            for j in range(self.current_grid_size):
                if i < len(self.buttons) and j < len(self.buttons[0]):
                    button = self.buttons[i][j]
                    # 只取消选择已选中的按钮
                    if button.is_selected:
                        button.toggle_selection()
    # 绘图函数
    def plot_raster(self):
        """绘制Raster图 - 使用真实NWB数据"""
        if not self.selected_channels:
            show_warning(self, "No Channels Selected", "Please select channels first.")
            return

        # 检查NWB文件
        if not hasattr(self, 'nwb_file_path') or not self.nwb_file_path or not os.path.exists(self.nwb_file_path):
            show_warning(self, "No NWB File Loaded", "Please load an NWB file first using 'Load NWB File' button.")
            return

        # 始终使用全部数据生成一张Raster图（合并数据时也只显示一张图）
        self._execute_raster_plot_no_segment()

    def _execute_raster_plot_no_segment(self):
        """执行Raster图绘制 - 使用整个NWB文件数据"""
        try:
            from pynwb import NWBHDF5IO
            import quantities as pq
            import neo

            spike_trains_selected = []

            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                    return

                units = nwbfile.units

                # 查找列名
                spike_col = None
                channel_col = None
                for col_name in units.colnames:
                    if 'spike' in col_name.lower() and 'time' in col_name.lower():
                        spike_col = col_name
                    if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                        channel_col = col_name

                if spike_col is None:
                    show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                    return

                # 获取总时长
                all_spike_times = []
                n_units = len(units)
                for i in range(n_units):
                    spike_times = units[spike_col][i]
                    if len(spike_times) > 0:
                        all_spike_times.extend(spike_times)

                if not all_spike_times:
                    show_warning(self, "No Spike Data", "No spike data found in NWB file.")
                    return

                t_start_sec = 0.0
                t_stop_sec = float(np.max(all_spike_times))

                # 遍历所有unit，找selected_channels对应的数据
                for i in range(n_units):
                    # 获取该unit的通道号
                    if channel_col is not None:
                        unit_channel = int(units[channel_col][i]) + 1
                    else:
                        unit_channel = i + 1

                    # 只处理选中的通道
                    if unit_channel not in self.selected_channels:
                        continue

                    # 获取spike时间
                    spike_times = units[spike_col][i]

                    # 创建neo.SpikeTrain对象
                    if len(spike_times) > 0:
                        spike_times_np = np.array(spike_times)
                        train = neo.SpikeTrain(
                            spike_times_np * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                    else:
                        train = neo.SpikeTrain(
                            np.array([]) * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                    spike_trains_selected.append(train)

                if len(spike_trains_selected) == 0:
                    show_warning(self, "No Data", "No spike data found for selected channels.")
                    return

            plot_raster(spike_trains_selected, list(range(len(spike_trains_selected))))

        except ImportError as e:
            show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
            return
        except Exception as e:
            import traceback
            traceback.print_exc()
            show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")

    def plot_asset_heatmap(self):
        """绘制ASSET同步事件热力图 - 使用真实NWB数据"""
        if not self.selected_channels:
            show_warning(self, "No Channels Selected", "Please select channels first.")
            return

        # 检查NWB文件
        if not hasattr(self, 'nwb_file_path') or not self.nwb_file_path or not os.path.exists(self.nwb_file_path):
            show_warning(self, "No NWB File Loaded", "Please load an NWB file first using 'Load NWB File' button.")
            return

        # 从UI读取参数：分析时间窗大小
        try:
            bin_size_ms = float(self.param_inputs[0].text())
            if bin_size_ms <= 0:
                show_warning(self, "Invalid Parameter", "分析时间窗大小必须大于0。")
                return
        except ValueError:
            show_warning(self, "Invalid Parameter", "请输入有效的分析时间窗大小（ms）。")
            return

        # 检查是否为合并数据，如果是，则对每个时间段分别绘图
        if self.is_merged_data and self.segment_info:
            self.plot_segmented_data(lambda s, e: self._execute_asset_heatmap_plot(s, e, bin_size_ms), "ASSET Synchronous Events")
        else:
            self._execute_asset_heatmap_no_segment(bin_size_ms)

    def _execute_asset_heatmap_no_segment(self, bin_size_ms):
        """执行ASSET热力图绘制 - 使用整个NWB文件数据"""
        try:
            from pynwb import NWBHDF5IO
            import quantities as pq
            import neo
            from ..elephant_plot.Histogram import convert_to_binned_array

            spike_trains_selected = []

            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                    return

                units = nwbfile.units

                # 查找列名
                spike_col = None
                channel_col = None
                for col_name in units.colnames:
                    if 'spike' in col_name.lower() and 'time' in col_name.lower():
                        spike_col = col_name
                    if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                        channel_col = col_name

                if spike_col is None:
                    show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                    return

                # 获取总时长
                all_spike_times = []
                n_units = len(units)
                for i in range(n_units):
                    spike_times = units[spike_col][i]
                    if len(spike_times) > 0:
                        all_spike_times.extend(spike_times)

                if not all_spike_times:
                    show_warning(self, "No Spike Data", "No spike data found in NWB file.")
                    return

                t_start_sec = 0.0
                t_stop_sec = float(np.max(all_spike_times))

                # 遍历所有unit，找selected_channels对应的数据
                for i in range(n_units):
                    # 获取该unit的通道号
                    if channel_col is not None:
                        unit_channel = int(units[channel_col][i]) + 1
                    else:
                        unit_channel = i + 1

                    # 只处理选中的通道
                    if unit_channel not in self.selected_channels:
                        continue

                    # 获取spike时间
                    spike_times = units[spike_col][i]

                    # 创建neo.SpikeTrain对象
                    if len(spike_times) > 0:
                        spike_times_np = np.array(spike_times)
                        train = neo.SpikeTrain(
                            spike_times_np * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                    else:
                        train = neo.SpikeTrain(
                            np.array([]) * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                    spike_trains_selected.append(train)

                if len(spike_trains_selected) == 0:
                    show_warning(self, "No Data", "No spike data found for selected channels.")
                    return

            print(f"[DEBUG ASSET] 读取到 {len(spike_trains_selected)} 个选中通道的spike数据")

            # 使用用户指定的bin_size
            bin_size_sec = bin_size_ms / 1000.0  # 毫秒转换为秒
            bin_size_pq = bin_size_sec * pq.s

            # 转换为binned array
            binned_array, actual_bin_size, actual_n_bins = convert_to_binned_array(
                spike_trains_selected, bin_size_pq
            )

            print(f"[DEBUG] binned_array shape: {binned_array.shape}")

            bin_size_for_plot = MockQuantity(bin_size_sec)  # parse_bin_size_to_seconds假设MockQuantity.magnitude为秒

            # 调用绘图函数
            plot_asset_single_heatmap(binned_array, spike_trains_selected, list(range(len(spike_trains_selected))), bin_size=bin_size_for_plot)

        except ImportError as e:
            show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
            return
        except Exception as e:
            import traceback
            traceback.print_exc()
            show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")

    def _execute_asset_heatmap_plot(self, start_time, end_time, bin_size_ms):
        """执行ASSET热力图绘制，使用指定的时间段"""
        try:
            from pynwb import NWBHDF5IO
            import quantities as pq
            import neo
            from ..elephant_plot.Histogram import convert_to_binned_array

            spike_trains_selected = []

            # 将毫秒转换为秒
            t_start_sec = start_time / 1000.0
            t_stop_sec = end_time / 1000.0

            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                    return

                units = nwbfile.units

                # 查找列名
                spike_col = None
                channel_col = None
                for col_name in units.colnames:
                    if 'spike' in col_name.lower() and 'time' in col_name.lower():
                        spike_col = col_name
                    if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                        channel_col = col_name

                if spike_col is None:
                    show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                    return

                n_units = len(units)

                # 遍历所有unit，找selected_channels对应的数据
                for i in range(n_units):
                    # 获取该unit的通道号
                    if channel_col is not None:
                        unit_channel = int(units[channel_col][i]) + 1
                    else:
                        unit_channel = i + 1

                    # 只处理选中的通道
                    if unit_channel not in self.selected_channels:
                        continue

                    # 获取spike时间
                    spike_times = units[spike_col][i]

                    if len(spike_times) == 0:
                        train = neo.SpikeTrain(
                            np.array([]) * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                        spike_trains_selected.append(train)
                        continue

                    # 转换为numpy数组
                    spike_times_np = np.array(spike_times)

                    # 过滤在 [t_start_sec, t_stop_sec] 范围内的spikes
                    spike_times_np = spike_times_np[spike_times_np >= t_start_sec]
                    spike_times_np = spike_times_np[spike_times_np <= t_stop_sec]

                    # 创建neo.SpikeTrain对象
                    train = neo.SpikeTrain(
                        spike_times_np * pq.s,
                        t_start=t_start_sec * pq.s,
                        t_stop=t_stop_sec * pq.s
                    )
                    spike_trains_selected.append(train)

                if len(spike_trains_selected) == 0:
                    show_warning(self, "No Data", f"No spike data found for selected channels in time range {start_time:.2f}ms - {end_time:.2f}ms.")
                    return

            print(f"[DEBUG ASSET] 读取到 {len(spike_trains_selected)} 个选中通道的spike数据 (时间段: {start_time:.2f}ms - {end_time:.2f}ms)")

            # 使用用户指定的bin_size
            bin_size_sec = bin_size_ms / 1000.0  # 毫秒转换为秒
            bin_size_pq = bin_size_sec * pq.s

            # 转换为binned array
            binned_array, actual_bin_size, actual_n_bins = convert_to_binned_array(
                spike_trains_selected, bin_size_pq
            )

            print(f"[DEBUG] binned_array shape: {binned_array.shape}")

            bin_size_for_plot = MockQuantity(bin_size_sec)  # parse_bin_size_to_seconds假设MockQuantity.magnitude为秒

            # 调用绘图函数
            plot_asset_single_heatmap(binned_array, spike_trains_selected, list(range(len(spike_trains_selected))), bin_size=bin_size_for_plot)

        except ImportError as e:
            show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
            return
        except Exception as e:
            import traceback
            traceback.print_exc()
            show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")

    def plot_mean_firing_rates(self):
        """绘制Mean Firing Rates - 使用用户指定时间范围从NWB文件加载数据"""
        if not self.selected_channels:
            show_warning(self, "No Channels Selected", "Please select channels first.")
            return

        # 检查NWB文件
        if not hasattr(self, 'nwb_file_path') or not self.nwb_file_path or not os.path.exists(self.nwb_file_path):
            show_warning(self, "No NWB File Loaded", "Please load an NWB file first using 'Load NWB File' button.")
            return

        # 从UI读取2个参数（单位：秒）
        try:
            start_time_sec = float(self.param_inputs[0].text())
            end_time_sec = float(self.param_inputs[1].text())
        except ValueError:
            show_warning(self, "Invalid Parameters", "请输入有效的数字参数（统计起始时间和结束时间）。")
            return

        # 验证参数: end_time > start_time
        if end_time_sec <= start_time_sec:
            show_warning(self, "Invalid Parameters", f"统计结束时间({end_time_sec}s)必须大于统计起始时间({start_time_sec}s)。")
            return

        # ========== 从NWB文件读取真实spike数据 ==========
        try:
            from pynwb import NWBHDF5IO
            import quantities as pq
            import neo

            # 用户输入已是秒，直接使用
            t_start_sec = start_time_sec
            t_stop_sec = end_time_sec

            # 定义一个默认的bin_size (50ms，用于计算神经元个体FiringRate柱状图)
            bin_size_sec = 0.05  # 50ms
            bin_size_pq = bin_size_sec * pq.s

            spike_trains_selected = []

            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                    return

                units = nwbfile.units

                # 查找列名
                spike_col = None
                channel_col = None
                for col_name in units.colnames:
                    if 'spike' in col_name.lower() and 'time' in col_name.lower():
                        spike_col = col_name
                    if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                        channel_col = col_name

                if spike_col is None:
                    show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                    return

                # 遍历所有unit，找selected_channels对应的数据
                n_units = len(units)
                for i in range(n_units):
                    # 获取该unit的通道号
                    if channel_col is not None:
                        unit_channel = int(units[channel_col][i]) + 1
                    else:
                        unit_channel = i + 1

                    # 只处理选中的通道
                    if unit_channel not in self.selected_channels:
                        continue

                    # 获取spike时间
                    spike_times = units[spike_col][i]

                    if len(spike_times) == 0:
                        # 没有spike的通道，创建空的SpikeTrain
                        empty_times = np.array([])
                        train = neo.SpikeTrain(
                            empty_times * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                        spike_trains_selected.append(train)
                        continue

                    # 转换为numpy数组
                    spike_times_np = np.array(spike_times)

                    # 过滤在 [t_start_sec, t_stop_sec] 范围内的spikes
                    if len(spike_times_np) > 0:
                        spike_times_np = spike_times_np[spike_times_np >= t_start_sec]
                        spike_times_np = spike_times_np[spike_times_np <= t_stop_sec]

                    # 创建neo.SpikeTrain对象
                    train = neo.SpikeTrain(
                        spike_times_np * pq.s,
                        t_start=t_start_sec * pq.s,
                        t_stop=t_stop_sec * pq.s
                    )
                    spike_trains_selected.append(train)

                if len(spike_trains_selected) == 0:
                    show_warning(self, "No Data", "No spike data found for selected channels in the specified time range.")
                    return

            print(f"[DEBUG 神经元个体FiringRate柱状图] 读取到 {len(spike_trains_selected)} 个选中通道的spike数据")
            print(f"[DEBUG] 时间范围: {start_time_sec}s - {end_time_sec}s")

            # 转换为binned array
            binned_array, actual_bin_size, actual_n_bins = convert_to_binned_array(
                spike_trains_selected, bin_size_pq
            )

            print(f"[DEBUG] binned_array shape: {binned_array.shape}")

            bin_size_for_plot = MockQuantity(bin_size_sec)

            # 调用绘图函数
            plot_firing_rates(binned_array, bin_size_for_plot)

        except ImportError as e:
            show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
            return
        except Exception as e:
            import traceback
            traceback.print_exc()
            show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
            return
    
    def _execute_mean_firing_rates_plot(self, start_time, end_time):
        """执行Mean Firing Rates图绘制，使用指定的时间段"""
        self.plot_mean_firing_rates()

    def plot_spike_train_distribution(self):
        """绘制Spike Train Distribution - 从NWB文件加载真实数据"""
        if not self.selected_channels:
            show_warning(self, "No Channels Selected", "Please select channels first.")
            return

        # 检查是否已加载NWB文件
        if not self.nwb_file_path:
            show_warning(self, "No NWB File", "请先加载NWB文件。")
            return

        # 检查是否为合并数据，如果是，则对每个时间段分别绘图
        if self.is_merged_data and self.segment_info:
            self.plot_segmented_data(self._execute_spike_train_distribution_plot, "Spike Train Distribution")
        else:
            # 使用整个记录时间范围
            try:
                from pynwb import NWBHDF5IO
                import quantities as pq
                import neo

                spike_trains_selected = []

                with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                    nwbfile = io.read()

                    if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                        show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                        return

                    units = nwbfile.units

                    # 查找列名
                    spike_col = None
                    channel_col = None
                    for col_name in units.colnames:
                        if 'spike' in col_name.lower() and 'time' in col_name.lower():
                            spike_col = col_name
                        if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                            channel_col = col_name

                    if spike_col is None:
                        show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                        return

                    # 获取整个记录的时间范围
                    t_start_sec = 0.0
                    t_stop_sec = 0.0
                    
                    # 遍历所有unit，找selected_channels对应的数据
                    n_units = len(units)
                    for i in range(n_units):
                        # 获取该unit的通道号
                        if channel_col is not None:
                            unit_channel = int(units[channel_col][i]) + 1
                        else:
                            unit_channel = i + 1

                        # 只处理选中的通道
                        if unit_channel not in self.selected_channels:
                            continue

                        # 获取spike时间
                        spike_times = units[spike_col][i]

                        if len(spike_times) == 0:
                            continue

                        # 转换为numpy数组
                        spike_times_np = np.array(spike_times)

                        # 更新最大时间
                        if len(spike_times_np) > 0:
                            t_stop_sec = max(t_stop_sec, float(np.max(spike_times_np)))

                    # 设置t_stop为最大spike时间+1秒
                    if t_stop_sec > 0:
                        t_stop_sec += 1.0
                    else:
                        t_stop_sec = 10.0  # 默认10秒

                    # 再次遍历，创建SpikeTrain对象
                    for i in range(n_units):
                        # 获取该unit的通道号
                        if channel_col is not None:
                            unit_channel = int(units[channel_col][i]) + 1
                        else:
                            unit_channel = i + 1

                        # 只处理选中的通道
                        if unit_channel not in self.selected_channels:
                            continue

                        # 获取spike时间
                        spike_times = units[spike_col][i]

                        if len(spike_times) == 0:
                            # 没有spike的通道，创建空的SpikeTrain
                            empty_times = np.array([])
                            train = neo.SpikeTrain(
                                empty_times * pq.s,
                                t_start=t_start_sec * pq.s,
                                t_stop=t_stop_sec * pq.s
                            )
                            spike_trains_selected.append(train)
                            continue

                        # 转换为numpy数组
                        spike_times_np = np.array(spike_times)

                        # 过滤在 [t_start_sec, t_stop_sec] 范围内的spikes
                        if len(spike_times_np) > 0:
                            spike_times_np = spike_times_np[spike_times_np >= t_start_sec]
                            spike_times_np = spike_times_np[spike_times_np <= t_stop_sec]

                        # 创建neo.SpikeTrain对象
                        train = neo.SpikeTrain(
                            spike_times_np * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                        spike_trains_selected.append(train)

                    if len(spike_trains_selected) == 0:
                        show_warning(self, "No Data", "No spike data found for selected channels.")
                        return

                print(f"[DEBUG 尖峰序列分布] 读取到 {len(spike_trains_selected)} 个选中通道的spike数据")
                print(f"[DEBUG] 时间范围: {t_start_sec}s - {t_stop_sec}s")

                # 定义bin_size (1秒，用于尖峰序列分布)
                bin_size_sec = 1.0  # 1秒
                bin_size_pq = bin_size_sec * pq.s

                # 转换为binned array
                binned_array, actual_bin_size, actual_n_bins = convert_to_binned_array(
                    spike_trains_selected, bin_size_pq
                )

                print(f"[DEBUG] binned_array shape: {binned_array.shape}")

                bin_size_for_plot = MockQuantity(bin_size_sec)  # parse_bin_size_to_seconds假设MockQuantity.magnitude为秒

                # 调用绘图函数
                plot_spike_train_distribution(binned_array, bin_size_for_plot, None)

            except ImportError as e:
                show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
                return
            except Exception as e:
                import traceback
                traceback.print_exc()
                show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
                return
    
    def _execute_spike_train_distribution_plot(self, start_time, end_time):
        """执行Spike Train Distribution图绘制，使用指定的时间段"""
        try:
            from pynwb import NWBHDF5IO
            import quantities as pq
            import neo

            # 转换单位
            t_start_sec = start_time / 1000.0  # 毫秒 -> 秒
            t_stop_sec = end_time / 1000.0    # 毫秒 -> 秒

            spike_trains_selected = []

            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                    return

                units = nwbfile.units

                # 查找列名
                spike_col = None
                channel_col = None
                for col_name in units.colnames:
                    if 'spike' in col_name.lower() and 'time' in col_name.lower():
                        spike_col = col_name
                    if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                        channel_col = col_name

                if spike_col is None:
                    show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                    return

                # 遍历所有unit，找selected_channels对应的数据
                n_units = len(units)
                for i in range(n_units):
                    # 获取该unit的通道号
                    if channel_col is not None:
                        unit_channel = int(units[channel_col][i]) + 1
                    else:
                        unit_channel = i + 1

                    # 只处理选中的通道
                    if unit_channel not in self.selected_channels:
                        continue

                    # 获取spike时间
                    spike_times = units[spike_col][i]

                    if len(spike_times) == 0:
                        # 没有spike的通道，创建空的SpikeTrain
                        empty_times = np.array([])
                        train = neo.SpikeTrain(
                            empty_times * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                        spike_trains_selected.append(train)
                        continue

                    # 转换为numpy数组
                    spike_times_np = np.array(spike_times)

                    # 过滤在 [t_start_sec, t_stop_sec] 范围内的spikes
                    if len(spike_times_np) > 0:
                        spike_times_np = spike_times_np[spike_times_np >= t_start_sec]
                        spike_times_np = spike_times_np[spike_times_np <= t_stop_sec]

                    # 创建neo.SpikeTrain对象
                    train = neo.SpikeTrain(
                        spike_times_np * pq.s,
                        t_start=t_start_sec * pq.s,
                        t_stop=t_stop_sec * pq.s
                    )
                    spike_trains_selected.append(train)

                if len(spike_trains_selected) == 0:
                    show_warning(self, "No Data", "No spike data found for selected channels in the specified time range.")
                    return

            print(f"[DEBUG 尖峰序列分布] 读取到 {len(spike_trains_selected)} 个选中通道的spike数据")
            print(f"[DEBUG] 时间范围: {start_time}ms - {end_time}ms")

            # 定义bin_size (1秒，用于尖峰序列分布)
            bin_size_sec = 1.0  # 1秒
            bin_size_pq = bin_size_sec * pq.s

            # 转换为binned array
            binned_array, actual_bin_size, actual_n_bins = convert_to_binned_array(
                spike_trains_selected, bin_size_pq
            )

            print(f"[DEBUG] binned_array shape: {binned_array.shape}")

            bin_size_for_plot = MockQuantity(bin_size_sec)  # parse_bin_size_to_seconds假设MockQuantity.magnitude为秒

            # 调用绘图函数
            plot_spike_train_distribution(binned_array, bin_size_for_plot, None)

        except ImportError as e:
            show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
            return
        except Exception as e:
            import traceback
            traceback.print_exc()
            show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
            return

    def plot_pairwise_correlation(self):
        """绘制Pairwise Correlation - 从NWB文件加载真实数据"""
        if not self.selected_channels:
            show_warning(self, "No Channels Selected", "Please select channels first.")
            return

        # 检查NWB文件
        if not hasattr(self, 'nwb_file_path') or not self.nwb_file_path or not os.path.exists(self.nwb_file_path):
            show_warning(self, "No NWB File Loaded", "Please load an NWB file first using 'Load NWB File' button.")
            return

        # 从UI读取参数：时间窗大小（单位：秒）
        try:
            bin_size_sec = float(self.param_inputs[0].text())
            if bin_size_sec <= 0:
                show_warning(self, "Invalid Parameter", "时间窗大小必须大于0。")
                return
        except ValueError:
            show_warning(self, "Invalid Parameter", "请输入有效的时间窗大小（s）。")
            return

        # ========== 从NWB文件读取真实spike数据 ==========
        try:
            from pynwb import NWBHDF5IO
            import quantities as pq
            import neo
            import warnings

            # 用户输入已是秒，直接使用
            bin_size_pq = bin_size_sec * pq.s

            spike_trains_selected = []

            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                    return

                units = nwbfile.units

                # 查找列名
                spike_col = None
                channel_col = None
                for col_name in units.colnames:
                    if 'spike' in col_name.lower() and 'time' in col_name.lower():
                        spike_col = col_name
                    if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                        channel_col = col_name

                if spike_col is None:
                    show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                    return

                # 获取文件的时间范围
                all_spike_times = []
                n_units = len(units)
                for i in range(n_units):
                    spike_times = units[spike_col][i]
                    if len(spike_times) > 0:
                        all_spike_times.extend(spike_times)

                if not all_spike_times:
                    show_warning(self, "No Spike Data", "No spike data found in NWB file.")
                    return

                t_start_sec = 0.0
                t_stop_sec = float(np.max(all_spike_times))

                # 遍历所有unit，找selected_channels对应的数据
                for i in range(n_units):
                    # 获取该unit的通道号
                    if channel_col is not None:
                        unit_channel = int(units[channel_col][i]) + 1
                    else:
                        unit_channel = i + 1

                    # 只处理选中的通道
                    if unit_channel not in self.selected_channels:
                        continue

                    # 获取spike时间
                    spike_times = units[spike_col][i]

                    # 创建neo.SpikeTrain对象
                    if len(spike_times) > 0:
                        spike_times_np = np.array(spike_times)
                        train = neo.SpikeTrain(
                            spike_times_np * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                    else:
                        # 没有spike的通道，创建空的SpikeTrain
                        train = neo.SpikeTrain(
                            np.array([]) * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                    spike_trains_selected.append(train)

                if len(spike_trains_selected) == 0:
                    show_warning(self, "No Data", "No spike data found for selected channels.")
                    return

            print(f"[DEBUG 成对相关性] 读取到 {len(spike_trains_selected)} 个选中通道的spike数据")
            print(f"[DEBUG] 时间范围: {t_start_sec:.2f}s - {t_stop_sec:.2f}s")

            # 转换为binned array
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r"Binning discarded.*last spike")
                warnings.filterwarnings("ignore", message=r"Binning discarded.*last spike\(s\)$")
                binned_array, actual_bin_size, actual_n_bins = convert_to_binned_array(
                    spike_trains_selected, bin_size_pq
                )

            print(f"[DEBUG] binned_array shape: {binned_array.shape}")

            # 计算皮尔逊相关系数矩阵
            corr_matrix = np.corrcoef(binned_array)

            # 处理NaN值（如果某个神经元在所有时间箱都没有spike，相关系数会是NaN）
            corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

            print(f"[DEBUG] corr_matrix shape: {corr_matrix.shape}")

            # 调用绘图函数
            plot_pairwise_correlation(binned_array, corr_matrix)

        except ImportError as e:
            show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
            return
        except Exception as e:
            import traceback
            traceback.print_exc()
            show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
            return
    
    def _execute_pairwise_correlation_plot(self, start_time, end_time):
        """执行Pairwise Correlation图绘制，使用指定的时间段"""
        self.plot_pairwise_correlation()

    def plot_cross_correlation(self):
        """绘制Cross-Correlation"""
        if not self.selected_channels:
            show_warning(self, "No Channels Selected", "Please select channels first.")
            return

        # 检查NWB文件
        if not hasattr(self, 'nwb_file_path') or not self.nwb_file_path or not os.path.exists(self.nwb_file_path):
            show_warning(self, "No NWB File Loaded", "Please load an NWB file first using 'Load NWB File' button.")
            return

        # 从UI读取参数：神经元1索引和神经元2索引（格式如"1-1"）
        try:
            neuron1_input = self.param_inputs[0].text().strip()
            neuron2_input = self.param_inputs[1].text().strip()

            # 解析"行-列"格式（如"1-1"）
            if '-' in neuron1_input:
                parts1 = neuron1_input.split('-')
                row1, col1 = int(parts1[0]), int(parts1[1])
                # 转换为通道号（1-based）
                channel1 = (row1 - 1) * self.current_grid_size + col1
            else:
                channel1 = int(neuron1_input)

            if '-' in neuron2_input:
                parts2 = neuron2_input.split('-')
                row2, col2 = int(parts2[0]), int(parts2[1])
                channel2 = (row2 - 1) * self.current_grid_size + col2
            else:
                channel2 = int(neuron2_input)
        except ValueError:
            show_warning(self, "Invalid Parameter", "请输入有效的神经元索引（如1-1, 2-3）。")
            return

        # 验证通道是否在选中列表中
        if channel1 not in self.selected_channels:
            show_warning(self, "Invalid Parameter", f"神经元 {neuron1_input} 不在选中通道列表中。")
            return
        if channel2 not in self.selected_channels:
            show_warning(self, "Invalid Parameter", f"神经元 {neuron2_input} 不在选中通道列表中。")
            return

        # ========== 从NWB文件读取真实spike数据计算互相关 ==========
        try:
            from pynwb import NWBHDF5IO
            import quantities as pq
            import neo

            # 使用固定的bin_size (50ms)
            bin_size_sec = 0.05  # 50ms
            bin_size_pq = bin_size_sec * pq.s

            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                    return

                units = nwbfile.units

                # 查找列名
                spike_col = None
                channel_col = None
                for col_name in units.colnames:
                    if 'spike' in col_name.lower() and 'time' in col_name.lower():
                        spike_col = col_name
                    if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                        channel_col = col_name

                if spike_col is None:
                    show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                    return

                # 获取文件的时间范围
                all_spike_times = []
                n_units = len(units)
                for i in range(n_units):
                    spike_times = units[spike_col][i]
                    if len(spike_times) > 0:
                        all_spike_times.extend(spike_times)

                if not all_spike_times:
                    show_warning(self, "No Spike Data", "No spike data found in NWB file.")
                    return

                t_start_sec = 0.0
                t_stop_sec = float(np.max(all_spike_times))

                # 遍历所有unit，找selected_channels对应的数据
                spike_trains_dict = {}  # {channel_id: spike_train}
                for i in range(n_units):
                    if channel_col is not None:
                        unit_channel = int(units[channel_col][i]) + 1
                    else:
                        unit_channel = i + 1

                    if unit_channel not in self.selected_channels:
                        continue

                    spike_times = units[spike_col][i]
                    if len(spike_times) > 0:
                        spike_times_np = np.array(spike_times)
                        train = neo.SpikeTrain(
                            spike_times_np * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                    else:
                        train = neo.SpikeTrain(
                            np.array([]) * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                    spike_trains_dict[unit_channel] = train

                if len(spike_trains_dict) < 2:
                    show_warning(self, "No Data", "Need at least 2 channels with spike data.")
                    return

            # 获取选中的两个通道
            train1 = spike_trains_dict.get(channel1)
            train2 = spike_trains_dict.get(channel2)

            if train1 is None or train2 is None:
                show_warning(self, "No Data", "One or both selected channels have no spike data.")
                return

            print(f"[DEBUG 互相关] 分析通道 {channel1} 和 {channel2}")
            print(f"[DEBUG] 时间范围: {t_start_sec:.2f}s - {t_stop_sec:.2f}s")

            # 计算互相关直方图 (CCH)
            cch_array, lags_array = self._compute_cross_correlation_histogram(
                train1.times.magnitude, train2.times.magnitude, bin_size_sec
            )

            print(f"[DEBUG] CCH shape: {cch_array.shape}, Lags shape: {lags_array.shape}")

            # 创建cch_matrix格式
            # 形状: (n_spike_channels, n_spike_channels, n_lags)
            # n_spike_channels = 只有有实际数据的通道数量
            n_spike_channels = len(spike_trains_dict)
            max_lags = len(lags_array)
            cch_matrix = np.zeros((n_spike_channels, n_spike_channels, max_lags))

            # 创建channel_list，用于建立通道号到矩阵索引的映射
            channel_list = list(spike_trains_dict.keys())  # e.g., [1, 5, 10, ...]
            channel_to_idx = {ch: i for i, ch in enumerate(channel_list)}

            # 找到两个通道在channel_list中的索引（即矩阵索引）
            idx1 = channel_to_idx[channel1]
            idx2 = channel_to_idx[channel2]
            cch_matrix[idx1, idx2, :] = cch_array

            # selected_neurons使用channel_list，用于绘图时显示通道号
            selected_neurons = channel_list

            # 调用绘图函数
            plot_cross_correlation(cch_matrix, selected_neurons, idx1, idx2, self.current_grid_size)

        except ImportError as e:
            show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
            return
        except Exception as e:
            import traceback
            traceback.print_exc()
            show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
            return

    def _compute_cross_correlation_histogram(self, spike_times1, spike_times2, bin_size, max_lag_bins=25):
        """
        计算两个spike trains的互相关直方图（向量化实现）

        参数:
        spike_times1: 第一个神经元的spike时间数组（秒）
        spike_times2: 第二个神经元的spike时间数组（秒）
        bin_size: 时间箱大小（秒）
        max_lag_bins: 最大滞后时间箱数

        返回:
        cch: 互相关直方图数组
        lags: 对应的时间滞后数组（以箱数为单位）
        """
        if len(spike_times1) == 0 or len(spike_times2) == 0:
            n_bins = 2 * max_lag_bins + 1
            return np.zeros(n_bins), np.arange(-max_lag_bins, max_lag_bins + 1)

        # 计算时间差矩阵（向量化广播）
        # spike_times1[:, None] - spike_times2[None, :] 生成所有 t1-t2 的差值
        diff_matrix = spike_times1[:, None] - spike_times2[None, :]
        # 转换为箱数
        lag_bins = diff_matrix / bin_size

        # 定义直方图的边界
        lag_range = np.arange(-max_lag_bins - 0.5, max_lag_bins + 1.5, 1)

        # 统计每个 lag bin 中的共发放次数
        cch, _ = np.histogram(lag_bins.flatten(), bins=lag_range)

        lags = np.arange(-max_lag_bins, max_lag_bins + 1)
        return cch.astype(float), lags
    
    def _execute_cross_correlation_plot(self, start_time, end_time):
        """执行Cross-Correlation图绘制，使用指定的时间段"""
        self.plot_cross_correlation()

    def parse_neuron_selection(self, neuron_str):
        """
        解析用户输入的神经元选择字符串
        支持格式: 1-1、4-3、5-5 或 1-1,4-3,5-5
        返回: 神经元索引列表
        """
        if not neuron_str or not neuron_str.strip():
            return None
        
        selected_neurons = []
        # 支持中文顿号和英文逗号作为分隔符
        neurons = neuron_str.replace('、', ',').split(',')
        
        for neuron in neurons:
            neuron = neuron.strip()
            if not neuron:
                continue
            
            # 解析格式如 "1-1"
            if '-' in neuron:
                parts = neuron.split('-')
                if len(parts) == 2:
                    try:
                        row = int(parts[0]) - 1  # 转换为0-based索引
                        col = int(parts[1]) - 1  # 转换为0-based索引
                        
                        # 根据当前网格大小计算通道号
                        channel_number = row * self.current_grid_size + col + 1  # 转换为1-based通道号
                        
                        # 检查通道是否在选中范围内
                        if 1 <= channel_number <= self.current_grid_size * self.current_grid_size:
                            selected_neurons.append(channel_number)
                        else:
                            show_warning(self, "Invalid Neuron", f"神经元 {neuron} 超出有效范围。")
                            return None
                    except ValueError:
                        show_warning(self, "格式错误", f"无法解析神经元格式: {neuron}。请使用格式如 1-1。")
                        return None
            else:
                show_warning(self, "格式错误", f"无效的神经元格式: {neuron}。请使用格式如 1-1。")
                return None
        
        if not selected_neurons:
            show_warning(self, "No Neurons", "未选择任何神经元。")
            return None
        
        return selected_neurons

    def plot_firing_rate_time_series(self):
        """绘制Firing Rate Time Series - 从NWB文件加载真实数据"""
        if not self.selected_channels:
            show_warning(self, "No Channels Selected", "Please select channels first.")
            return

        # 检查是否已加载NWB文件
        if not self.nwb_file_path:
            show_warning(self, "No NWB File", "请先加载NWB文件。")
            return

        # 解析用户输入的神经元选择
        neuron_input = self.param_inputs[0].text().strip()
        user_selected_neurons = self.parse_neuron_selection(neuron_input)
        
        if user_selected_neurons is None:
            return
        
        # 检查用户选择的神经元是否在已选通道中
        valid_neurons = [ch for ch in user_selected_neurons if ch in self.selected_channels]
        if not valid_neurons:
            show_warning(self, "Invalid Selection", f"所选神经元 {neuron_input} 不在已启用的通道中。请先在网格中选择这些通道。")
            return

        # 检查是否为合并数据，如果是，则对每个时间段分别绘图
        if self.is_merged_data and self.segment_info:
            self.plot_segmented_data(lambda start, end: self._execute_firing_rate_time_series_plot(start, end, valid_neurons), "Firing Rate Time Series")
        else:
            # 使用整个记录时间范围
            try:
                from pynwb import NWBHDF5IO
                import quantities as pq
                import neo

                spike_trains_selected = []

                with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                    nwbfile = io.read()

                    if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                        show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                        return

                    units = nwbfile.units

                    # 查找列名
                    spike_col = None
                    channel_col = None
                    for col_name in units.colnames:
                        if 'spike' in col_name.lower() and 'time' in col_name.lower():
                            spike_col = col_name
                        if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                            channel_col = col_name

                    if spike_col is None:
                        show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                        return

                    # 获取整个记录的时间范围
                    t_start_sec = 0.0
                    t_stop_sec = 0.0
                    
                    # 遍历所有unit，找valid_neurons对应的数据
                    n_units = len(units)
                    for i in range(n_units):
                        # 获取该unit的通道号
                        if channel_col is not None:
                            unit_channel = int(units[channel_col][i]) + 1
                        else:
                            unit_channel = i + 1

                        # 只处理用户选择的通道
                        if unit_channel not in valid_neurons:
                            continue

                        # 获取spike时间
                        spike_times = units[spike_col][i]

                        if len(spike_times) == 0:
                            continue

                        # 转换为numpy数组
                        spike_times_np = np.array(spike_times)

                        # 更新最大时间
                        if len(spike_times_np) > 0:
                            t_stop_sec = max(t_stop_sec, float(np.max(spike_times_np)))

                    # 设置t_stop为最大spike时间+1秒
                    if t_stop_sec > 0:
                        t_stop_sec += 1.0
                    else:
                        t_stop_sec = 10.0  # 默认10秒

                    # 再次遍历，创建SpikeTrain对象
                    for i in range(n_units):
                        # 获取该unit的通道号
                        if channel_col is not None:
                            unit_channel = int(units[channel_col][i]) + 1
                        else:
                            unit_channel = i + 1

                        # 只处理用户选择的通道
                        if unit_channel not in valid_neurons:
                            continue

                        # 获取spike时间
                        spike_times = units[spike_col][i]

                        if len(spike_times) == 0:
                            # 没有spike的通道，创建空的SpikeTrain
                            empty_times = np.array([])
                            train = neo.SpikeTrain(
                                empty_times * pq.s,
                                t_start=t_start_sec * pq.s,
                                t_stop=t_stop_sec * pq.s
                            )
                            spike_trains_selected.append(train)
                            continue

                        # 转换为numpy数组
                        spike_times_np = np.array(spike_times)

                        # 过滤在 [t_start_sec, t_stop_sec] 范围内的spikes
                        if len(spike_times_np) > 0:
                            spike_times_np = spike_times_np[spike_times_np >= t_start_sec]
                            spike_times_np = spike_times_np[spike_times_np <= t_stop_sec]

                        # 创建neo.SpikeTrain对象
                        train = neo.SpikeTrain(
                            spike_times_np * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                        spike_trains_selected.append(train)

                    if len(spike_trains_selected) == 0:
                        show_warning(self, "No Data", "No spike data found for selected neurons.")
                        return

                print(f"[DEBUG 神经元个体FiringRate折线图] 读取到 {len(spike_trains_selected)} 个选中神经元的spike数据")
                print(f"[DEBUG] 时间范围: {t_start_sec}s - {t_stop_sec}s")

                # 定义bin_size (100ms，用于发放率时间序列)
                bin_size_sec = 0.1  # 100ms
                bin_size_pq = bin_size_sec * pq.s

                # 转换为binned array
                binned_array, actual_bin_size, actual_n_bins = convert_to_binned_array(
                    spike_trains_selected, bin_size_pq
                )

                print(f"[DEBUG] binned_array shape: {binned_array.shape}")

                bin_size_for_plot = MockQuantity(bin_size_sec)  # parse_bin_size_to_seconds假设MockQuantity.magnitude为秒

                # 调用绘图函数，传入None表示不使用selected_channels过滤
                plot_firing_rate_time_series(binned_array, bin_size_for_plot, None)

            except ImportError as e:
                show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
                return
            except Exception as e:
                import traceback
                traceback.print_exc()
                show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
                return
    
    def _execute_firing_rate_time_series_plot(self, start_time, end_time, valid_neurons=None):
        """执行Firing Rate Time Series图绘制，使用指定的时间段"""
        try:
            from pynwb import NWBHDF5IO
            import quantities as pq
            import neo

            # 转换单位
            t_start_sec = start_time / 1000.0  # 毫秒 -> 秒
            t_stop_sec = end_time / 1000.0    # 毫秒 -> 秒

            spike_trains_selected = []

            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                    return

                units = nwbfile.units

                # 查找列名
                spike_col = None
                channel_col = None
                for col_name in units.colnames:
                    if 'spike' in col_name.lower() and 'time' in col_name.lower():
                        spike_col = col_name
                    if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                        channel_col = col_name

                if spike_col is None:
                    show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                    return

                # 遍历所有unit，找valid_neurons对应的数据
                n_units = len(units)
                target_channels = valid_neurons if valid_neurons is not None else self.selected_channels
                for i in range(n_units):
                    # 获取该unit的通道号
                    if channel_col is not None:
                        unit_channel = int(units[channel_col][i]) + 1
                    else:
                        unit_channel = i + 1

                    # 只处理用户选择的通道（如果提供了valid_neurons）或选中的通道
                    if unit_channel not in target_channels:
                        continue

                    # 获取spike时间
                    spike_times = units[spike_col][i]

                    if len(spike_times) == 0:
                        # 没有spike的通道，创建空的SpikeTrain
                        empty_times = np.array([])
                        train = neo.SpikeTrain(
                            empty_times * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                        spike_trains_selected.append(train)
                        continue

                    # 转换为numpy数组
                    spike_times_np = np.array(spike_times)

                    # 过滤在 [t_start_sec, t_stop_sec] 范围内的spikes
                    if len(spike_times_np) > 0:
                        spike_times_np = spike_times_np[spike_times_np >= t_start_sec]
                        spike_times_np = spike_times_np[spike_times_np <= t_stop_sec]

                    # 创建neo.SpikeTrain对象
                    train = neo.SpikeTrain(
                        spike_times_np * pq.s,
                        t_start=t_start_sec * pq.s,
                        t_stop=t_stop_sec * pq.s
                    )
                    spike_trains_selected.append(train)

                if len(spike_trains_selected) == 0:
                    show_warning(self, "No Data", "No spike data found for selected channels in the specified time range.")
                    return

            print(f"[DEBUG 神经元个体FiringRate折线图] 读取到 {len(spike_trains_selected)} 个选中通道的spike数据")
            print(f"[DEBUG] 时间范围: {start_time}ms - {end_time}ms")

            # 定义bin_size (100ms，用于发放率时间序列)
            bin_size_sec = 0.1  # 100ms
            bin_size_pq = bin_size_sec * pq.s

            # 转换为binned array
            binned_array, actual_bin_size, actual_n_bins = convert_to_binned_array(
                spike_trains_selected, bin_size_pq
            )

            print(f"[DEBUG] binned_array shape: {binned_array.shape}")

            bin_size_for_plot = MockQuantity(bin_size_sec)  # parse_bin_size_to_seconds假设MockQuantity.magnitude为秒

            # 调用绘图函数
            plot_firing_rate_time_series(binned_array, bin_size_for_plot, None)

        except ImportError as e:
            show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
            return
        except Exception as e:
            import traceback
            traceback.print_exc()
            show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
            return

    def plot_activity_pattern_clustering(self):
        """绘制神经元活动模式聚类分析图 - 从NWB文件加载真实数据"""
        if not self.selected_channels:
            show_warning(self, "No Channels Selected", "Please select channels first.")
            return

        # 检查NWB文件
        if not hasattr(self, 'nwb_file_path') or not self.nwb_file_path:
            show_warning(self, "No NWB File", "请先加载NWB文件。")
            return

        # 从UI读取bin_size参数（单位：秒）
        try:
            bin_size_text = self.param_inputs[0].text().strip()
            if not bin_size_text:
                # 如果用户未输入，使用默认值0.05s
                bin_size_sec = 0.05
            else:
                bin_size_sec = float(bin_size_text)
                if bin_size_sec <= 0:
                    show_warning(self, "Invalid Parameter", "时间箱大小必须大于0。")
                    return
        except ValueError:
            show_warning(self, "Invalid Parameter", "请输入有效的时间箱大小（s）。")
            return

        # 检查是否为合并数据，如果是，则对每个时间段分别绘图
        if self.is_merged_data and self.segment_info:
            self.plot_segmented_data(lambda s, e: self._execute_activity_pattern_clustering_plot(s, e, bin_size_sec), "Activity Pattern Clustering")
        else:
            # 从NWB文件读取数据并生成binned_array
            try:
                from pynwb import NWBHDF5IO
                import quantities as pq
                import neo
                from ..elephant_plot.Histogram import convert_to_binned_array

                spike_trains_selected = []

                with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                    nwbfile = io.read()

                    if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                        show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                        return

                    units = nwbfile.units

                    # 查找列名
                    spike_col = None
                    channel_col = None
                    for col_name in units.colnames:
                        if 'spike' in col_name.lower() and 'time' in col_name.lower():
                            spike_col = col_name
                        if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                            channel_col = col_name

                    if spike_col is None:
                        show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                        return

                    # 获取时间范围
                    t_start_sec = 0.0
                    t_stop_sec = 0.0

                    # 遍历所有unit，找selected_channels对应的数据
                    n_units = len(units)
                    for i in range(n_units):
                        if channel_col is not None:
                            unit_channel = int(units[channel_col][i]) + 1
                        else:
                            unit_channel = i + 1

                        if unit_channel not in self.selected_channels:
                            continue

                        spike_times = units[spike_col][i]
                        if len(spike_times) > 0:
                            spike_times_np = np.array(spike_times)
                            t_stop_sec = max(t_stop_sec, float(np.max(spike_times_np)))

                    if t_stop_sec > 0:
                        t_stop_sec += 1.0
                    else:
                        t_stop_sec = 10.0

                    # 创建SpikeTrain对象
                    for i in range(n_units):
                        if channel_col is not None:
                            unit_channel = int(units[channel_col][i]) + 1
                        else:
                            unit_channel = i + 1

                        if unit_channel not in self.selected_channels:
                            continue

                        spike_times = units[spike_col][i]

                        if len(spike_times) == 0:
                            empty_times = np.array([])
                            train = neo.SpikeTrain(
                                empty_times * pq.s,
                                t_start=t_start_sec * pq.s,
                                t_stop=t_stop_sec * pq.s
                            )
                            spike_trains_selected.append(train)
                        else:
                            spike_times_np = np.array(spike_times)
                            spike_times_np = spike_times_np[spike_times_np >= t_start_sec]
                            spike_times_np = spike_times_np[spike_times_np <= t_stop_sec]

                            train = neo.SpikeTrain(
                                spike_times_np * pq.s,
                                t_start=t_start_sec * pq.s,
                                t_stop=t_stop_sec * pq.s
                            )
                            spike_trains_selected.append(train)

                    if len(spike_trains_selected) == 0:
                        show_warning(self, "No Data", "No spike data found for selected channels.")
                        return

                # 转换为binned_array（使用用户指定的bin size，已是秒）
                bin_size_pq = bin_size_sec * pq.s
                binned_array, actual_bin_size, n_bins = convert_to_binned_array(
                    spike_trains_selected, bin_size_pq
                )

                print(f"[DEBUG 神经元活动模式聚类分析] binned_array shape: {binned_array.shape}")
                print(f"[DEBUG] bin_size={bin_size_sec}s, 神经元数量: {len(spike_trains_selected)}, 时间箱数量: {n_bins}")

                # 调用绘图函数
                plot_activity_pattern(binned_array, list(range(len(spike_trains_selected))))

            except ImportError as e:
                show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
                return
            except Exception as e:
                import traceback
                traceback.print_exc()
                show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
                return

    def _execute_activity_pattern_clustering_plot(self, start_time, end_time, bin_size_sec=0.05):
        """执行神经元活动模式聚类分析图绘制，使用指定的时间段"""
        try:
            from pynwb import NWBHDF5IO
            import quantities as pq
            import neo
            from ..elephant_plot.Histogram import convert_to_binned_array

            # 转换单位（start_time/end_time来自plot_segmented_data，单位为毫秒）
            t_start_sec = start_time / 1000.0  # 毫秒 -> 秒
            t_stop_sec = end_time / 1000.0    # 毫秒 -> 秒

            spike_trains_selected = []

            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                    return

                units = nwbfile.units

                # 查找列名
                spike_col = None
                channel_col = None
                for col_name in units.colnames:
                    if 'spike' in col_name.lower() and 'time' in col_name.lower():
                        spike_col = col_name
                    if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                        channel_col = col_name

                if spike_col is None:
                    show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                    return

                # 遍历所有unit，找selected_channels对应的数据
                n_units = len(units)
                for i in range(n_units):
                    if channel_col is not None:
                        unit_channel = int(units[channel_col][i]) + 1
                    else:
                        unit_channel = i + 1

                    if unit_channel not in self.selected_channels:
                        continue

                    spike_times = units[spike_col][i]

                    if len(spike_times) == 0:
                        empty_times = np.array([])
                        train = neo.SpikeTrain(
                            empty_times * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                        spike_trains_selected.append(train)
                    else:
                        spike_times_np = np.array(spike_times)
                        spike_times_np = spike_times_np[spike_times_np >= t_start_sec]
                        spike_times_np = spike_times_np[spike_times_np <= t_stop_sec]

                        train = neo.SpikeTrain(
                            spike_times_np * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                        spike_trains_selected.append(train)

                if len(spike_trains_selected) == 0:
                    show_warning(self, "No Data", "No spike data found for selected channels in the specified time range.")
                    return

            # 转换为binned_array（使用用户指定的bin size，已是秒）
            bin_size_pq = bin_size_sec * pq.s
            binned_array, actual_bin_size, n_bins = convert_to_binned_array(
                spike_trains_selected, bin_size_pq
            )

            print(f"[DEBUG 神经元活动模式聚类分析] binned_array shape: {binned_array.shape}")
            print(f"[DEBUG] bin_size={bin_size_sec}s, 时间范围: {start_time}ms - {end_time}ms")
            print(f"[DEBUG] 神经元数量: {len(spike_trains_selected)}, 时间箱数量: {n_bins}")

            # 调用绘图函数
            plot_activity_pattern(binned_array, list(range(len(spike_trains_selected))))

        except ImportError as e:
            show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
            return
        except Exception as e:
            import traceback
            traceback.print_exc()
            show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
            return

    def plot_firing_rate_distribution(self):
        """绘制Firing Rate Distribution - 从NWB文件加载真实数据"""
        if not self.selected_channels:
            show_warning(self, "No Channels Selected", "Please select channels first.")
            return

        # 检查是否已加载NWB文件
        if not self.nwb_file_path:
            show_warning(self, "No NWB File", "请先加载NWB文件。")
            return

        # 检查是否为合并数据，如果是，则对每个时间段分别绘图
        if self.is_merged_data and self.segment_info:
            self.plot_segmented_data(self._execute_firing_rate_distribution_plot, "Firing Rate Distribution")
        else:
            # 使用整个记录时间范围
            try:
                from pynwb import NWBHDF5IO
                import quantities as pq
                import neo

                spike_trains_selected = []

                with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                    nwbfile = io.read()

                    if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                        show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                        return

                    units = nwbfile.units

                    # 查找列名
                    spike_col = None
                    channel_col = None
                    for col_name in units.colnames:
                        if 'spike' in col_name.lower() and 'time' in col_name.lower():
                            spike_col = col_name
                        if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                            channel_col = col_name

                    if spike_col is None:
                        show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                        return

                    # 获取整个记录的时间范围
                    t_start_sec = 0.0
                    t_stop_sec = 0.0
                    
                    # 遍历所有unit，找selected_channels对应的数据
                    n_units = len(units)
                    for i in range(n_units):
                        # 获取该unit的通道号
                        if channel_col is not None:
                            unit_channel = int(units[channel_col][i]) + 1
                        else:
                            unit_channel = i + 1

                        # 只处理选中的通道
                        if unit_channel not in self.selected_channels:
                            continue

                        # 获取spike时间
                        spike_times = units[spike_col][i]

                        if len(spike_times) == 0:
                            continue

                        # 转换为numpy数组
                        spike_times_np = np.array(spike_times)

                        # 更新最大时间
                        if len(spike_times_np) > 0:
                            t_stop_sec = max(t_stop_sec, float(np.max(spike_times_np)))

                    # 设置t_stop为最大spike时间+1秒
                    if t_stop_sec > 0:
                        t_stop_sec += 1.0
                    else:
                        t_stop_sec = 10.0  # 默认10秒

                    # 再次遍历，创建SpikeTrain对象
                    for i in range(n_units):
                        # 获取该unit的通道号
                        if channel_col is not None:
                            unit_channel = int(units[channel_col][i]) + 1
                        else:
                            unit_channel = i + 1

                        # 只处理选中的通道
                        if unit_channel not in self.selected_channels:
                            continue

                        # 获取spike时间
                        spike_times = units[spike_col][i]

                        if len(spike_times) == 0:
                            # 没有spike的通道，创建空的SpikeTrain
                            empty_times = np.array([])
                            train = neo.SpikeTrain(
                                empty_times * pq.s,
                                t_start=t_start_sec * pq.s,
                                t_stop=t_stop_sec * pq.s
                            )
                            spike_trains_selected.append(train)
                            continue

                        # 转换为numpy数组
                        spike_times_np = np.array(spike_times)

                        # 过滤在 [t_start_sec, t_stop_sec] 范围内的spikes
                        if len(spike_times_np) > 0:
                            spike_times_np = spike_times_np[spike_times_np >= t_start_sec]
                            spike_times_np = spike_times_np[spike_times_np <= t_stop_sec]

                        # 创建neo.SpikeTrain对象
                        train = neo.SpikeTrain(
                            spike_times_np * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                        spike_trains_selected.append(train)

                    if len(spike_trains_selected) == 0:
                        show_warning(self, "No Data", "No spike data found for selected channels.")
                        return

                print(f"[DEBUG 发放率分布直方图] 读取到 {len(spike_trains_selected)} 个选中通道的spike数据")
                print(f"[DEBUG] 时间范围: {t_start_sec}s - {t_stop_sec}s")

                # 定义bin_size (100ms，用于计算发放率)
                bin_size_sec = 0.1  # 100ms
                bin_size_pq = bin_size_sec * pq.s

                # 转换为binned array
                binned_array, actual_bin_size, actual_n_bins = convert_to_binned_array(
                    spike_trains_selected, bin_size_pq
                )

                print(f"[DEBUG] binned_array shape: {binned_array.shape}")

                bin_size_for_plot = MockQuantity(bin_size_sec)  # parse_bin_size_to_seconds假设MockQuantity.magnitude为秒

                # 调用绘图函数
                plot_firing_rate_distribution(binned_array, bin_size_for_plot, None)

            except ImportError as e:
                show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
                return
            except Exception as e:
                import traceback
                traceback.print_exc()
                show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
                return
    
    def _execute_firing_rate_distribution_plot(self, start_time, end_time):
        """执行Firing Rate Distribution图绘制，使用指定的时间段"""
        try:
            from pynwb import NWBHDF5IO
            import quantities as pq
            import neo

            # 转换单位
            t_start_sec = start_time / 1000.0  # 毫秒 -> 秒
            t_stop_sec = end_time / 1000.0    # 毫秒 -> 秒

            spike_trains_selected = []

            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                    return

                units = nwbfile.units

                # 查找列名
                spike_col = None
                channel_col = None
                for col_name in units.colnames:
                    if 'spike' in col_name.lower() and 'time' in col_name.lower():
                        spike_col = col_name
                    if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                        channel_col = col_name

                if spike_col is None:
                    show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                    return

                # 遍历所有unit，找selected_channels对应的数据
                n_units = len(units)
                for i in range(n_units):
                    # 获取该unit的通道号
                    if channel_col is not None:
                        unit_channel = int(units[channel_col][i]) + 1
                    else:
                        unit_channel = i + 1

                    # 只处理选中的通道
                    if unit_channel not in self.selected_channels:
                        continue

                    # 获取spike时间
                    spike_times = units[spike_col][i]

                    if len(spike_times) == 0:
                        # 没有spike的通道，创建空的SpikeTrain
                        empty_times = np.array([])
                        train = neo.SpikeTrain(
                            empty_times * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                        spike_trains_selected.append(train)
                        continue

                    # 转换为numpy数组
                    spike_times_np = np.array(spike_times)

                    # 过滤在 [t_start_sec, t_stop_sec] 范围内的spikes
                    if len(spike_times_np) > 0:
                        spike_times_np = spike_times_np[spike_times_np >= t_start_sec]
                        spike_times_np = spike_times_np[spike_times_np <= t_stop_sec]

                    # 创建neo.SpikeTrain对象
                    train = neo.SpikeTrain(
                        spike_times_np * pq.s,
                        t_start=t_start_sec * pq.s,
                        t_stop=t_stop_sec * pq.s
                    )
                    spike_trains_selected.append(train)

                if len(spike_trains_selected) == 0:
                    show_warning(self, "No Data", "No spike data found for selected channels in the specified time range.")
                    return

            print(f"[DEBUG 发放率分布直方图] 读取到 {len(spike_trains_selected)} 个选中通道的spike数据")
            print(f"[DEBUG] 时间范围: {start_time}ms - {end_time}ms")

            # 定义bin_size (100ms，用于计算发放率)
            bin_size_sec = 0.1  # 100ms
            bin_size_pq = bin_size_sec * pq.s

            # 转换为binned array
            binned_array, actual_bin_size, actual_n_bins = convert_to_binned_array(
                spike_trains_selected, bin_size_pq
            )

            print(f"[DEBUG] binned_array shape: {binned_array.shape}")

            bin_size_for_plot = MockQuantity(bin_size_sec)  # parse_bin_size_to_seconds假设MockQuantity.magnitude为秒

            # 调用绘图函数
            plot_firing_rate_distribution(binned_array, bin_size_for_plot, None)

        except ImportError as e:
            show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
            return
        except Exception as e:
            import traceback
            traceback.print_exc()
            show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
            return

    def plot_interspike_interval(self):
        """绘制Interspike Interval - 从NWB文件加载真实数据"""
        if not self.selected_channels:
            show_warning(self, "No Channels Selected", "Please select channels first.")
            return

        # 检查是否已加载NWB文件
        if not self.nwb_file_path:
            show_warning(self, "No NWB File", "请先加载NWB文件。")
            return

        # 从参数框获取神经元选择
        neuron_str = self.param_inputs[0].text().strip()
        if not neuron_str:
            show_warning(self, "No Neuron Selected", "请输入神经元序号（格式如1-1）。")
            return

        # 解析神经元坐标
        try:
            if '-' in neuron_str:
                parts = neuron_str.split('-')
                row = int(parts[0]) - 1  # 转换为0-based索引
                col = int(parts[1]) - 1
                channel_number = row * self.current_grid_size + col + 1
            else:
                # 如果只输入数字，直接使用
                channel_number = int(neuron_str)
        except (ValueError, IndexError):
            show_warning(self, "格式错误", "神经元序号格式错误，请使用格式如1-1。")
            return

        # 检查该通道是否在选中的通道中
        if channel_number not in self.selected_channels:
            show_warning(
                self, "通道未选择", f"通道 {channel_number} 不在已选中的通道列表中。请先在右侧方格矩阵中选择该通道。"
            )
            return

        # 找到该通道在 selected_channels 中的索引
        neuron_idx = self.selected_channels.index(channel_number)

        # 检查是否为合并数据，如果是，则对每个时间段分别绘图
        if self.is_merged_data and self.segment_info:
            self.plot_segmented_data(self._execute_interspike_interval_plot, "Interspike Interval")
        else:
            # 从NWB文件加载真实数据
            try:
                from pynwb import NWBHDF5IO
                import quantities as pq
                import neo

                spike_trains_selected = []

                with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                    nwbfile = io.read()

                    if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                        show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                        return

                    units = nwbfile.units

                    # 查找列名
                    spike_col = None
                    channel_col = None
                    for col_name in units.colnames:
                        if 'spike' in col_name.lower() and 'time' in col_name.lower():
                            spike_col = col_name
                        if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                            channel_col = col_name

                    if spike_col is None:
                        show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                        return

                    # 获取整个记录的时间范围
                    t_start_sec = 0.0
                    t_stop_sec = 0.0
                    
                    # 遍历所有unit，找selected_channels对应的数据
                    n_units = len(units)
                    for i in range(n_units):
                        # 获取该unit的通道号
                        if channel_col is not None:
                            unit_channel = int(units[channel_col][i]) + 1
                        else:
                            unit_channel = i + 1

                        # 只处理选中的通道
                        if unit_channel not in self.selected_channels:
                            continue

                        # 获取spike时间
                        spike_times = units[spike_col][i]

                        if len(spike_times) == 0:
                            continue

                        # 转换为numpy数组
                        spike_times_np = np.array(spike_times)

                        # 更新最大时间
                        if len(spike_times_np) > 0:
                            t_stop_sec = max(t_stop_sec, float(np.max(spike_times_np)))

                    # 设置t_stop为最大spike时间+1秒
                    if t_stop_sec > 0:
                        t_stop_sec += 1.0
                    else:
                        t_stop_sec = 10.0  # 默认10秒

                    # 按照 selected_channels 的顺序创建 SpikeTrain 列表
                    # 这样可以确保索引与 selected_channels 完全对应
                    for channel_number in self.selected_channels:
                        # 在 NWB units 中查找该通道
                        found = False
                        for i in range(n_units):
                            # 获取该unit的通道号
                            if channel_col is not None:
                                unit_channel = int(units[channel_col][i]) + 1
                            else:
                                unit_channel = i + 1

                            # 找到匹配的通道
                            if unit_channel == channel_number:
                                found = True
                                # 获取spike时间
                                spike_times = units[spike_col][i]

                                if len(spike_times) == 0:
                                    # 没有spike的通道，创建空的SpikeTrain
                                    empty_times = np.array([])
                                    train = neo.SpikeTrain(
                                        empty_times * pq.s,
                                        t_start=t_start_sec * pq.s,
                                        t_stop=t_stop_sec * pq.s
                                    )
                                    spike_trains_selected.append(train)
                                else:
                                    # 转换为numpy数组
                                    spike_times_np = np.array(spike_times)

                                    # 过滤在 [t_start_sec, t_stop_sec] 范围内的spikes
                                    if len(spike_times_np) > 0:
                                        spike_times_np = spike_times_np[spike_times_np >= t_start_sec]
                                        spike_times_np = spike_times_np[spike_times_np <= t_stop_sec]

                                    # 创建neo.SpikeTrain对象
                                    train = neo.SpikeTrain(
                                        spike_times_np * pq.s,
                                        t_start=t_start_sec * pq.s,
                                        t_stop=t_stop_sec * pq.s
                                    )
                                    spike_trains_selected.append(train)
                                break
                        
                        # 如果在 NWB 文件中没有找到该通道，创建空的 SpikeTrain
                        if not found:
                            empty_times = np.array([])
                            train = neo.SpikeTrain(
                                empty_times * pq.s,
                                t_start=t_start_sec * pq.s,
                                t_stop=t_stop_sec * pq.s
                            )
                            spike_trains_selected.append(train)
                            print(f"[WARNING] 通道 {channel_number} 在NWB文件中未找到，创建空SpikeTrain")

                    if len(spike_trains_selected) == 0:
                        show_warning(self, "No Data", "No spike data found for selected channels.")
                        return

                print(f"[DEBUG ISI分析] 读取到 {len(spike_trains_selected)} 个选中通道的spike数据")
                print(f"[DEBUG] 时间范围: {t_start_sec}s - {t_stop_sec}s")
                print(f"[DEBUG] selected_channels 数量: {len(self.selected_channels)}, spike_trains 数量: {len(spike_trains_selected)}")

                # 调用绘图函数
                plot_interspike_interval(spike_trains_selected, self.selected_channels, neuron_idx)

            except ImportError as e:
                show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
                return
            except Exception as e:
                import traceback
                traceback.print_exc()
                show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
                return
    
    def _execute_interspike_interval_plot(self, start_time, end_time):
        """执行Interspike Interval图绘制，使用指定的时间段"""
        try:
            from pynwb import NWBHDF5IO
            import quantities as pq
            import neo

            # 从参数框获取神经元选择
            neuron_str = self.param_inputs[0].text().strip()
            if not neuron_str:
                show_warning(self, "No Neuron Selected", "请输入神经元序号（格式如1-1）。")
                return

            # 解析神经元坐标
            try:
                if '-' in neuron_str:
                    parts = neuron_str.split('-')
                    row = int(parts[0]) - 1  # 转换为0-based索引
                    col = int(parts[1]) - 1
                    channel_number = row * self.current_grid_size + col + 1
                else:
                    # 如果只输入数字，直接使用
                    channel_number = int(neuron_str)
            except (ValueError, IndexError):
                show_warning(self, "格式错误", "神经元序号格式错误，请使用格式如1-1。")
                return

            # 检查该通道是否在选中的通道中
            if channel_number not in self.selected_channels:
                show_warning(
                    self, "通道未选择", f"通道 {channel_number} 不在已选中的通道列表中。请先在右侧方格矩阵中选择该通道。"
                )
                return

            # 找到该通道在 selected_channels 中的索引
            neuron_idx = self.selected_channels.index(channel_number)

            # 转换单位
            t_start_sec = start_time / 1000.0  # 毫秒 -> 秒
            t_stop_sec = end_time / 1000.0    # 毫秒 -> 秒

            spike_trains_selected = []

            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                    return

                units = nwbfile.units

                # 查找列名
                spike_col = None
                channel_col = None
                for col_name in units.colnames:
                    if 'spike' in col_name.lower() and 'time' in col_name.lower():
                        spike_col = col_name
                    if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                        channel_col = col_name

                if spike_col is None:
                    show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                    return

                # 按照 selected_channels 的顺序创建 SpikeTrain 列表
                # 这样可以确保索引与 selected_channels 完全对应
                n_units = len(units)
                for channel_number in self.selected_channels:
                    # 在 NWB units 中查找该通道
                    found = False
                    for i in range(n_units):
                        # 获取该unit的通道号
                        if channel_col is not None:
                            unit_channel = int(units[channel_col][i]) + 1
                        else:
                            unit_channel = i + 1

                        # 找到匹配的通道
                        if unit_channel == channel_number:
                            found = True
                            # 获取spike时间
                            spike_times = units[spike_col][i]

                            if len(spike_times) == 0:
                                # 没有spike的通道，创建空的SpikeTrain
                                empty_times = np.array([])
                                train = neo.SpikeTrain(
                                    empty_times * pq.s,
                                    t_start=t_start_sec * pq.s,
                                    t_stop=t_stop_sec * pq.s
                                )
                                spike_trains_selected.append(train)
                            else:
                                # 转换为numpy数组
                                spike_times_np = np.array(spike_times)

                                # 过滤在 [t_start_sec, t_stop_sec] 范围内的spikes
                                if len(spike_times_np) > 0:
                                    spike_times_np = spike_times_np[spike_times_np >= t_start_sec]
                                    spike_times_np = spike_times_np[spike_times_np <= t_stop_sec]

                                # 创建neo.SpikeTrain对象
                                train = neo.SpikeTrain(
                                    spike_times_np * pq.s,
                                    t_start=t_start_sec * pq.s,
                                    t_stop=t_stop_sec * pq.s
                                )
                                spike_trains_selected.append(train)
                            break
                    
                    # 如果在 NWB 文件中没有找到该通道，创建空的 SpikeTrain
                    if not found:
                        empty_times = np.array([])
                        train = neo.SpikeTrain(
                            empty_times * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                        spike_trains_selected.append(train)
                        print(f"[WARNING] 通道 {channel_number} 在NWB文件中未找到，创建空SpikeTrain")

                if len(spike_trains_selected) == 0:
                    show_warning(self, "No Data", "No spike data found for selected channels in the specified time range.")
                    return

            print(f"[DEBUG ISI分析] 读取到 {len(spike_trains_selected)} 个选中通道的spike数据")
            print(f"[DEBUG] 时间范围: {start_time}ms - {end_time}ms")
            print(f"[DEBUG] selected_channels 数量: {len(self.selected_channels)}, spike_trains 数量: {len(spike_trains_selected)}")

            # 调用绘图函数
            plot_interspike_interval(spike_trains_selected, self.selected_channels, neuron_idx)

        except ImportError as e:
            show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
            return
        except Exception as e:
            import traceback
            traceback.print_exc()
            show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
            return

    def plot_sttc(self):
        """绘制STTC图 - 始终使用全部数据生成一张图（STTC需要足够长的时间窗口）"""
        if not self.selected_channels:
            show_warning(self, "No Channels Selected", "Please select channels first.")
            return

        # 使用当前已加载的NWB文件路径，如果不存在则提示用户加载文件
        if not hasattr(self, 'nwb_file_path') or not self.nwb_file_path or not os.path.exists(self.nwb_file_path):
            show_warning(self, "No NWB File Loaded", "Please load an NWB file first using 'Load NWB File' button.")
            return
        
        try:
            # 创建现代化进度对话框
            progress = CustomProgressDialog(
                parent=self,
                title="STTC Processing",
                subtitle="Running STTC analysis...",
                cancelable=True
            )
            
            def update_progress(value, message):
                progress.setProgress(int(value))
                progress.setLabelText(tr(message))
                QApplication.processEvents()
                return not progress.wasCanceled()
            
            # 如果是合并数据，将分段边界转换为秒传给绘图函数用于标注
            segment_boundaries_s = None
            if self.is_merged_data and self.segment_info:
                # 提取分段边界时间点（毫秒→秒），去重
                boundaries = set()
                for start_ms, end_ms in self.segment_info:
                    boundaries.add(start_ms / 1000.0)
                    boundaries.add(end_ms / 1000.0)
                segment_boundaries_s = sorted(boundaries)
            
            # 执行STTC绘图，使用全部数据，传递分段边界用于标注
            result = plot_probe_layout_with_good_channels_and_correlation(
                self.nwb_file_path, 'sttc', update_progress,
                max_channels=50, time_range=None,
                selected_channels=self.selected_channels,
                segment_boundaries=segment_boundaries_s
            )
            
            progress.close()
            
            # 检查返回结果
            if result is False:
                show_warning(self, "STTC Warning",
                            "No sufficient spike data found for STTC analysis.\n"
                            "Please check if the selected channels have enough spikes.")
            else:
                show_info(self, "STTC Analysis", "STTC analysis has been completed successfully!")
        except Exception as e:
            if 'progress' in locals():
                progress.close()
            show_error(self, "Error", f"An error occurred while plotting STTC: {str(e)}")

    def plot_histogram(self):
        """
        绘制Histogram - 使用真实NWB数据
        """
        if not self.selected_channels:
            show_warning(self, "No Channels Selected", "Please select channels first.")
            return

        # 检查NWB文件
        if not hasattr(self, 'nwb_file_path') or not self.nwb_file_path or not os.path.exists(self.nwb_file_path):
            show_warning(self, "No NWB File Loaded", "Please load an NWB file first using 'Load NWB File' button.")
            return

        # 从UI读取4个参数
        try:
            n_timepoints = int(self.param_inputs[0].text())
            bin_size_sec = float(self.param_inputs[1].text())
            start_time_sec = float(self.param_inputs[2].text())
            end_time_sec = float(self.param_inputs[3].text())
        except ValueError:
            show_warning(self, "Invalid Parameters", "请输入有效的数字参数。")
            return

        # 验证参数: end_time > start_time
        if end_time_sec <= start_time_sec:
            show_warning(self, "Invalid Parameters", f"绘图终止时间({end_time_sec}s)必须大于绘图起始时间({start_time_sec}s)。")
            return

        # 计算总时长
        total_duration_sec = end_time_sec - start_time_sec

        # 验证参数一致性: n_timepoints ≈ total_duration_sec / bin_size_sec
        expected_n_timepoints = total_duration_sec / bin_size_sec
        if abs(expected_n_timepoints - n_timepoints) > 0.01:
            reply = ask_yes_no(
                self, "参数不一致",
                f"绘图时间范围 / 单个时间窗大小 = {total_duration_sec}s / {bin_size_sec}s = {expected_n_timepoints:.2f}\n"
                f"与时间窗个数 {n_timepoints} 不一致。\n\n是否使用 终止时间={start_time_sec + n_timepoints * bin_size_sec}s 重新计算终止时间？"
            )
            if reply:
                end_time_sec = start_time_sec + n_timepoints * bin_size_sec
                self.param_inputs[3].setText(str(int(end_time_sec)))
                total_duration_sec = end_time_sec - start_time_sec
            else:
                return

        # ========== 获取选中通道的最大 spike 时间 ==========
        selected_channels_max_time_sec = None
        try:
            from pynwb import NWBHDF5IO

            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    selected_channels_max_time_sec = None
                else:
                    units = nwbfile.units
                    spike_col = None
                    channel_col = None
                    for col_name in units.colnames:
                        if 'spike' in col_name.lower() and 'time' in col_name.lower():
                            spike_col = col_name
                        if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                            channel_col = col_name

                    if spike_col is not None:
                        all_max_times = []
                        for i in range(len(units)):
                            if channel_col is not None:
                                unit_channel = int(units[channel_col][i]) + 1
                            else:
                                unit_channel = i + 1

                            if unit_channel in self.selected_channels:
                                spike_times = units[spike_col][i]
                                if len(spike_times) > 0:
                                    all_max_times.append(float(np.max(spike_times)))  # NWB中spike时间单位为秒

                        if all_max_times:
                            selected_channels_max_time_sec = max(all_max_times)
        except Exception:
            selected_channels_max_time_sec = None

        # 检查用户输入时长是否超出选中通道的实际数据范围
        if selected_channels_max_time_sec is not None:
            if end_time_sec > selected_channels_max_time_sec:
                reply = ask_yes_no(
                    self, "时长超出选中通道数据范围",
                    f"您输入的终止时间 {end_time_sec}s 超过了选中通道的最长 spike 时间 {selected_channels_max_time_sec:.2f}s。\n"
                    f"将自动调整终止时间为选中通道的最长 spike 时间。\n\n是否继续？",
                    yes_text="是", no_text="否"
                )
                if reply:
                    end_time_sec = selected_channels_max_time_sec
                    self.param_inputs[3].setText(str(int(end_time_sec)))
                    total_duration_sec = end_time_sec - start_time_sec
                    # 根据新的终止时间重新计算时间窗个数
                    n_timepoints = int(total_duration_sec / bin_size_sec)
                    self.param_inputs[0].setText(str(n_timepoints))
                else:
                    return

        # ========== 从NWB文件读取真实spike数据 ==========
        try:
            from pynwb import NWBHDF5IO
            import quantities as pq
            import neo

            # 用户输入已是秒，直接使用
            t_start_sec = start_time_sec
            # 精确计算 t_stop: 使用 n_timepoints * bin_size 确保bin数量精确
            t_stop_sec = t_start_sec + n_timepoints * bin_size_sec

            spike_trains_selected = []

            with NWBHDF5IO(self.nwb_file_path, mode="r") as io:
                nwbfile = io.read()

                if not hasattr(nwbfile, 'units') or nwbfile.units is None:
                    show_warning(self, "No Spike Data", "NWB file contains no spike data (units).")
                    return

                units = nwbfile.units

                # 查找列名
                spike_col = None
                channel_col = None
                for col_name in units.colnames:
                    if 'spike' in col_name.lower() and 'time' in col_name.lower():
                        spike_col = col_name
                    if 'ch' in col_name.lower() or 'channel' in col_name.lower():
                        channel_col = col_name

                if spike_col is None:
                    show_warning(self, "No Spike Times", "Cannot find spike times column in NWB file.")
                    return

                # 获取单位总数
                n_units = len(units)

                # 遍历所有unit，找selected_channels对应的数据
                for i in range(n_units):
                    # 获取该unit的通道号
                    if channel_col is not None:
                        unit_channel = int(units[channel_col][i]) + 1
                    else:
                        unit_channel = i + 1  # 如果没有通道列，使用索引+1

                    # 只处理选中的通道
                    if unit_channel not in self.selected_channels:
                        continue

                    # 获取spike时间
                    spike_times = units[spike_col][i]

                    if len(spike_times) == 0:
                        # 没有spike的通道，创建空的SpikeTrain
                        empty_times = np.array([])
                        train = neo.SpikeTrain(
                            empty_times * pq.s,
                            t_start=t_start_sec * pq.s,
                            t_stop=t_stop_sec * pq.s
                        )
                        spike_trains_selected.append(train)
                        continue

                    # 转换为numpy数组
                    spike_times_np = np.array(spike_times)

                    # 过滤在 [t_start_sec, t_stop_sec] 范围内的spikes
                    if len(spike_times_np) > 0:
                        # 过滤掉小于t_start的spikes
                        spike_times_np = spike_times_np[spike_times_np >= t_start_sec]
                        # 过滤掉大于t_stop的spikes
                        spike_times_np = spike_times_np[spike_times_np <= t_stop_sec]

                    # 创建neo.SpikeTrain对象
                    train = neo.SpikeTrain(
                        spike_times_np * pq.s,
                        t_start=t_start_sec * pq.s,
                        t_stop=t_stop_sec * pq.s
                    )
                    spike_trains_selected.append(train)

                if len(spike_trains_selected) == 0:
                    show_warning(self, "No Data", "No spike data found for selected channels in the specified time range.")
                    return

            print(f"[DEBUG] 读取到 {len(spike_trains_selected)} 个选中通道的spike数据")
            print(f"[DEBUG] 时间范围: {start_time_sec}s - {end_time_sec}s")
            print(f"[DEBUG] bin_size: {bin_size_sec}s, n_timepoints: {n_timepoints}")

            # 转换为binned array
            bin_size_pq = bin_size_sec * pq.s  # elephant需要pq.Quantity

            # 抑制elephant BinnedSpikeTrain的警告（bin边界对齐导致的spike丢弃）
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r"Binning discarded.*last spike")
                warnings.filterwarnings("ignore", message=r"Binning discarded.*last spike\(s\)$")
                binned_array, actual_bin_size, actual_n_bins = convert_to_binned_array(
                    spike_trains_selected, bin_size_pq
                )

            print(f"[DEBUG] binned_array shape: {binned_array.shape}")

            # 创建MockSpikeTrain对象用于绘图（携带正确的时间范围信息）
            class MockSpikeTrain:
                def __init__(self, t_start_val, t_stop_val):
                    self.t_start = t_start_val
                    self.t_stop = t_stop_val

            uniform_trains = [MockSpikeTrain(t_start_sec, t_stop_sec) for _ in range(len(spike_trains_selected))]

            bin_size_obj = MockQuantity(bin_size_sec)

            # 调用热力图函数
            plot_style1_heatmap(
                binned_array,
                uniform_trains,
                bin_size_obj,
                channel_ids=[ch for ch in self.selected_channels]
            )

        except ImportError as e:
            show_error(self, "Import Error", f"缺少必要的库: {str(e)}")
            return
        except Exception as e:
            import traceback
            traceback.print_exc()
            show_error(self, "Error", f"读取NWB数据时出错: {str(e)}")
            return
    
    def _execute_histogram_plot(self, start_time, end_time):
        """执行Histogram图绘制，使用指定的时间段"""
        if self.binned_array is None or self.bin_size is None:
            show_warning(self, "No Data", "请先加载NWB文件。")
            return

        # 选择指定的通道
        selected_binned_array = self.binned_array[self.selected_channels]

        # 将端点时间(毫秒)转换为秒
        actual_t_start = start_time / 1000.0  # ms -> s
        actual_t_stop = end_time / 1000.0    # ms -> s

        # 计算该时间段覆盖多少个原始时间箱
        segment_duration_ms = end_time - start_time  # 毫秒
        original_bin_size_ms = self.bin_size.magnitude  # self.bin_size 已经是毫秒值

        # 调试打印
        print(f"[DEBUG _execute_histogram_plot] start_time={start_time}ms, end_time={end_time}ms, segment_duration={segment_duration_ms}ms")
        print(f"[DEBUG] self.bin_size.magnitude={original_bin_size_ms}ms, n_timepoints={selected_binned_array.shape[1]}")

        # 创建统一时间范围的伪SpikeTrain对象用于绘图
        uniform_trains = []
        for i in range(len(self.selected_channels)):
            class MockSpikeTrain:
                def __init__(self, idx):
                    self.t_start = actual_t_start
                    self.t_stop = actual_t_stop
            uniform_trains.append(MockSpikeTrain(i))

        # 直接使用原始 bin_size，不做转换
        aggregated_data = selected_binned_array
        actual_bin_size = self.bin_size  # 原始 bin size
        print(f"[DEBUG] 使用原始数据: {aggregated_data.shape[1]} 时间点, bin={original_bin_size_ms}ms")

        # 调用热力图函数绘制选定通道的热力图，使用原始时间窗和实际通道号
        plot_style1_heatmap(aggregated_data, uniform_trains, actual_bin_size,
                           channel_ids=[ch + 1 for ch in self.selected_channels])

    def get_toggle_button_text(self):
        """获取切换按钮的文本"""
        if self.current_grid_size == 16:
            return "Switch 32x32"
        else:
            return "Switch 16x16"

    def toggle_grid_size(self):
        """切换网格大小在16x16和32x32之间"""
        if self.current_grid_size == 16:
            new_size = 32
        else:
            new_size = 16
        
        # 显示加载提示
        original_text = self.toggle_grid_button.text()
        self.toggle_grid_button.setText(tr("切换中..."))
        QApplication.processEvents()  # 立即更新界面
        
        # 重新创建网格
        self.recreate_grid(new_size)
        
        # 更新按钮文本
        if hasattr(self, 'toggle_grid_button'):
            self.toggle_grid_button.setText(self.get_toggle_button_text())
        
        # 重置滚动条位置到最左上角
        if hasattr(self, 'grid_container_widget'):
            # 获取滚动区域
            scroll_area = self.grid_container_widget.scroll_area
            # 重置垂直和水平滚动条位置到最开始
            scroll_area.verticalScrollBar().setValue(0)
            scroll_area.horizontalScrollBar().setValue(0)

    def recreate_grid(self, new_size):
        """重新创建网格布局"""
        # 保存当前选中的通道
        current_selected = self.selected_channels
        
        # 更新网格大小
        self.current_grid_size = new_size
        
        # 暂时阻止界面更新以提高性能
        self.grid_container_widget.content_widget.setUpdatesEnabled(False)
        
        # 清除现有的按钮引用
        if hasattr(self, 'buttons') and self.buttons:
            # 隐藏整个网格容器以避免布局更新过程中的闪烁
            self.grid_container_widget.setVisible(False)
            
            for row in self.buttons:
                for button in row:
                    if button is not None:
                        button.setParent(None)  # 从父控件中移除按钮
                        button.deleteLater()   # 标记按钮稍后删除
            self.buttons = []  # 清空按钮列表
        
        # 使用ScrollableGridContainer的更新方法
        self.grid_container_widget.update_grid_size(new_size)
        self.grid_buttons_layout = self.grid_container_widget.get_grid_layout()
        self.buttons = []

        # 批量添加按钮，提高性能
        total_buttons = self.current_grid_size * self.current_grid_size

        # 通道信息只读一次：旧实现在每个按钮的循环里重新打开 NWB 文件，
        # 32×32 网格会读 1024 次，切换网格时肉眼可见地卡。
        available_channels = list(getattr(self, 'available_channels', []) or [])
        good_channels = set(getattr(self, 'good_channel_set', set()) or set())
        has_nwb = bool(
            getattr(self, 'nwb_file_path', None)
            and os.path.exists(self.nwb_file_path)
        )
        if has_nwb and not available_channels:
            try:
                available_channels, good_channels = self.read_channel_sets_from_nwb(self.nwb_file_path)
                self.available_channels = available_channels
                self.good_channel_set = good_channels
            except Exception:
                available_channels, good_channels = [], set()

        # good-only 开关生效时，新网格也只放开 good 通道
        enabled_channels = self._filtered_channels(available_channels, good_channels)
        
        # 如果按钮总数很多，显示进度
        if total_buttons > 512:  # 如果超过512个按钮（如32x32=1024）
            progress_step = total_buttons // 20  # 分20个步骤更新进度
            processed = 0
            
        for i in range(self.current_grid_size):
            row_buttons = []
            for j in range(self.current_grid_size):
                button = GridButton(i+1, j+1, self.current_grid_size)
                # 根据是否加载了NWB文件来设置按钮状态
                if not enabled_channels:
                    button.set_channel_enabled(False)  # 没有NWB文件时禁用所有按钮
                    button.set_channel_good(False)
                else:
                    channel_number = i * self.current_grid_size + j + 1
                    button.set_channel_enabled(channel_number in enabled_channels)
                    button.set_channel_good(channel_number in good_channels)
                        
                self.grid_buttons_layout.addWidget(button, i, j)
                row_buttons.append(button)
                
                # 更新进度
                if total_buttons > 512:
                    processed += 1
                    if processed % progress_step == 0:
                        # 更新按钮文本显示进度
                        percentage = (processed / total_buttons) * 100
                        if hasattr(self, 'toggle_grid_button'):
                            self.toggle_grid_button.setText(tr("切换中... {}%").format(f"{percentage:.0f}"))
                        QApplication.processEvents()  # 处理事件，让界面更新
                        
            self.buttons.append(row_buttons)
        
        # 确保进度条完成
        if total_buttons > 512 and hasattr(self, 'toggle_grid_button'):
            self.toggle_grid_button.setText(self.get_toggle_button_text())
        
        # 重置选中的通道
        self.selected_channels = []
        
        # 更新提示信息
        self.instruction_label.setVisible(True)
        if not hasattr(self, 'nwb_file_path') or not self.nwb_file_path or not os.path.exists(self.nwb_file_path):
            self.instruction_label.setText(tr("Please load an NWB file first using 'Load NWB File' button"))
        else:
            self.instruction_label.setText(tr("Please select channels on the right grid before clicking analysis tools"))
        
        # 禁用分析按钮
        for button in self.analysis_buttons:
            button.setEnabled(False)
            
        # 重置滚动条位置到最左上角
        self.grid_container_widget.scroll_area.verticalScrollBar().setValue(0)
        self.grid_container_widget.scroll_area.horizontalScrollBar().setValue(0)

        # 同步右上角网格尺寸标志按钮的激活样式
        self._update_grid_size_buttons(new_size)
        
        # 32x32模式下隐藏STTC选项，16x16模式下恢复
        self._update_sttc_visibility(new_size)
        
        # 重新启用界面更新并强制刷新
        self.grid_container_widget.content_widget.setUpdatesEnabled(True)
        
        # 先显示网格容器，然后更新界面
        self.grid_container_widget.setVisible(True)
        QApplication.processEvents()  # 强制处理所有挂起的事件
        self.grid_container_widget.content_widget.update()

    def _update_sttc_visibility(self, grid_size):
        """根据网格大小控制STTC选项的显示/隐藏

        32x32模式下隐藏STTC选项（因为32x32需要H5文件支持），
        16x16模式下恢复STTC选项。
        """
        sttc_key = "STTC"
        current_items = [self.chart_combo.itemData(i) for i in range(self.chart_combo.count())]

        if grid_size == 32:
            # 隐藏STTC：如果当前选中的是STTC，先切换到其他图表
            if self.chart_combo.currentData() == sttc_key:
                # 切换到第一个可用图表
                if current_items and len(current_items) > 1:
                    first_item = current_items[0] if current_items[0] != sttc_key else current_items[1]
                    self.chart_combo.setCurrentIndex(self.chart_combo.findData(first_item))
            # 从下拉框中移除STTC选项
            if sttc_key in current_items:
                idx = self.chart_combo.findData(sttc_key)
                if idx >= 0:
                    self.chart_combo.removeItem(idx)
        else:
            # 恢复STTC选项（如果不存在则添加回去，按原始顺序放在ISI分析之后）
            if sttc_key not in current_items:
                # 找到ISI分析的位置，将STTC插入其后
                isi_idx = self.chart_combo.findData("ISI分析")
                if isi_idx >= 0:
                    self.chart_combo.insertItem(isi_idx + 1, tr(sttc_key), sttc_key)
                else:
                    # 找不到ISI分析则追加到末尾
                    self.chart_combo.addItem(tr(sttc_key), sttc_key)

        # 更新工具数量显示
        if hasattr(self, 'tools_badge'):
            count = self.chart_combo.count()
            self.tools_badge.setText(f"{count} TOOLS AVAILABLE")

    def enable_auto_analysis(self):
        """启用分析按钮"""
        for button in self.analysis_buttons:
            button.setEnabled(True)

    def plot_segmented_data(self, plot_func, plot_name):
        """对每个时间段分别执行绘图"""
        if not self.segment_info:
            show_warning(self, "No Segment Info", f"No segment information found for {plot_name} analysis.")
            return
        
        # 显示现代化进度对话框
        total_segments = len(self.segment_info)
        progress_dialog = CustomProgressDialog(
            parent=self,
            title=f"{plot_name} Segmented Analysis",
            subtitle=f"Processing {plot_name} for {total_segments} time segments...",
            cancelable=True
        )
        progress_dialog.show()

        success_count = 0
        error_count = 0

        for i, (start_time, end_time) in enumerate(self.segment_info):
            # 更新进度
            progress_dialog.setProgress(int((i / total_segments) * 100))
            progress_dialog.setLabelText(f"Processing segment {i+1}/{total_segments}: {start_time:.2f}ms - {end_time:.2f}ms")
            QApplication.processEvents()
            
            if progress_dialog.wasCanceled():
                show_info(self, f"{plot_name} Analysis Cancelled", f"{plot_name} analysis was cancelled by user.")
                return
            
            try:
                # 执行绘图函数
                plot_func(start_time, end_time)
                success_count += 1
            except Exception as e:
                error_count += 1
                print(f"Error plotting {plot_name} for segment {start_time:.2f}ms - {end_time:.2f}ms: {str(e)}")
        
        # 完成进度
        progress_dialog.setProgress(100)
        
        # 显示完成信息
        show_info(self, f"{plot_name} Analysis Complete",
                  f"Segmented {plot_name} analysis completed.\n"
                  f"Successfully processed: {success_count} segments\n"
                  f"Failed: {error_count} segments")


class MockQuantity:
    def __init__(self, magnitude):
        self.magnitude = magnitude


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    # 确保在显示窗口后将其居中
    window.show()
    window.centerOnScreen()
    sys.exit(app.exec())
