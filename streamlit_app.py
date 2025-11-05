#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
医院手术耗材统计分析工具 - Streamlit Web界面

主要功能：
1. 数据上传和管理
2. 交互式数据分析
3. 可视化图表展示
4. 报告生成和导出
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timedelta
import plotly.graph_objects as go
import io
import base64

# 添加src目录到路径
src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    from data_processor import HospitalDataProcessor
    from analysis_engine import HospitalAnalysisEngine
    from visualization import ChartGenerator, DashboardBuilder, AnomalyVisualizer, ReportGenerator
    from advanced_analyzer import (ColumnAnalyzer, HierarchicalFilter, FlexibleAggregator, 
                                  AdvancedAnomalyFilter, MonthlyComparator, DataExporter)
    from enhanced_trend_analyzer import EnhancedTrendAnalyzer, MetricScaleAnalyzer
    from cache_manager import CacheManager
except ImportError as e:
    st.error(f"导入模块失败: {e}")
    st.error("请确保在项目根目录下运行: streamlit run streamlit_app.py")
    st.stop()

# 页面配置
st.set_page_config(
    page_title="医院手术耗材统计分析工具",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .sidebar-section {
        margin-bottom: 2rem;
    }
    .upload-section {
        border: 2px dashed #cccccc;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


class HospitalAnalysisApp:
    """医院分析应用主类"""
    
    def __init__(self):
        self.data_processor = HospitalDataProcessor()
        self.analysis_engine = HospitalAnalysisEngine()
        self.chart_generator = ChartGenerator()
        self.dashboard_builder = DashboardBuilder()
        self.anomaly_visualizer = AnomalyVisualizer()
        self.report_generator = ReportGenerator()
        
        # 新增高级分析器
        self.column_analyzer = ColumnAnalyzer()
        self.hierarchical_filter = HierarchicalFilter()
        self.flexible_aggregator = FlexibleAggregator()
        self.advanced_anomaly_filter = AdvancedAnomalyFilter()
        self.monthly_comparator = MonthlyComparator()
        self.data_exporter = DataExporter()
        self.enhanced_trend_analyzer = EnhancedTrendAnalyzer()
        self.metric_scale_analyzer = MetricScaleAnalyzer()
        self.cache_manager = CacheManager()
        
        # 初始化session state
        if 'processed_data' not in st.session_state:
            st.session_state.processed_data = {}
        if 'analysis_results' not in st.session_state:
            st.session_state.analysis_results = {}
        if 'current_month' not in st.session_state:
            st.session_state.current_month = None
        if 'cache_loaded' not in st.session_state:
            st.session_state.cache_loaded = False
        
        # 自动加载缓存数据
        self._auto_load_cache()
        if 'column_info' not in st.session_state:
            st.session_state.column_info = {}
        if 'hierarchy_data' not in st.session_state:
            st.session_state.hierarchy_data = {}
    
    def _auto_load_cache(self):
        """自动加载缓存数据"""
        if not st.session_state.cache_loaded:
            try:
                cached_data = self.cache_manager.load_all_data()
                if cached_data:
                    st.session_state.processed_data.update(cached_data)
                    st.session_state.cache_loaded = True
                    
                    # 设置当前月份为最新月份
                    if cached_data and not st.session_state.current_month:
                        st.session_state.current_month = sorted(cached_data.keys())[-1]
            except Exception as e:
                pass  # 静默失败，不影响启动
    
    def _render_cache_status(self):
        """渲染缓存状态"""
        stats = self.cache_manager.get_cache_statistics()
        
        if stats['total_months'] > 0:
            st.sidebar.success(f"💾 已加载: {stats['total_months']}个月")
            st.sidebar.caption(f"📊 总记录: {stats['total_records']:,}条")
            st.sidebar.caption(f"💿 缓存: {stats['total_size_mb']:.2f}MB")
            
            with st.sidebar.expander("📅 数据月份"):
                for month in stats['months']:
                    info = stats['details'][month]
                    st.caption(f"• {month} ({info['record_count']:,}条)")
        else:
            st.sidebar.info("💾 暂无缓存数据")
    
    def _render_cached_data_section(self):
        """渲染缓存数据部分"""
        st.markdown("### 💾 已缓存的数据")
        
        stats = self.cache_manager.get_cache_statistics()
        
        if stats['total_months'] > 0:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("数据月份", f"{stats['total_months']}个")
            with col2:
                st.metric("总记录数", f"{stats['total_records']:,}条")
            with col3:
                st.metric("缓存大小", f"{stats['total_size_mb']:.2f}MB")
            
            # 显示详细列表
            with st.expander("📋 查看详情", expanded=True):
                for month in stats['months']:
                    info = stats['details'][month]
                    col1, col2, col3 = st.columns([3, 2, 1])
                    
                    with col1:
                        st.write(f"**{month}**")
                        st.caption(f"文件: {info['file_name']}")
                    
                    with col2:
                        st.write(f"{info['record_count']:,}条记录")
                        st.caption(f"{info['file_size']/1024:.1f}KB")
                    
                    with col3:
                        if st.button("🗑️", key=f"del_{month}", help="删除此缓存"):
                            if self.cache_manager.delete_cache(month):
                                st.success(f"已删除 {month}")
                                del st.session_state.processed_data[month]
                                st.rerun()
            
            # 缓存管理按钮
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🔄 刷新缓存"):
                    self.cache_manager.refresh_cache_info()
                    st.session_state.cache_loaded = False
                    st.success("缓存已刷新")
                    st.rerun()
            
            with col2:
                if st.button("🗑️ 清空所有缓存", type="secondary"):
                    if self.cache_manager.clear_all_cache():
                        st.session_state.processed_data = {}
                        st.session_state.cache_loaded = False
                        st.success("所有缓存已清空")
                        st.rerun()
        else:
            st.info("📭 暂无缓存数据，请上传文件后自动保存")
    
    def run(self):
        """运行应用"""
        # 主标题
        st.markdown('<h1 class="main-header">🏥 医院手术耗材统计分析工具</h1>', 
                   unsafe_allow_html=True)
        
        # 侧边栏
        self.render_sidebar()
        
        # 主内容区域
        self.render_main_content()
    
    def render_sidebar(self):
        """渲染侧边栏"""
        st.sidebar.markdown("## 📊 功能导航")
        
        # 显示缓存状态
        self._render_cache_status()
        
        st.sidebar.markdown("---")
        
        # 页面选择
        page = st.sidebar.selectbox(
            "选择功能页面",
            ["数据上传", "数据概览", "趋势分析", "异常检测", 
             "灵活分析面板", "月度平均对比", "高级异常筛选", "报告生成"]
        )
        st.session_state.current_page = page
        
        # 数据管理部分
        st.sidebar.markdown("### 📁 数据管理")
        
        if st.session_state.processed_data:
            st.sidebar.success(f"已加载 {len(st.session_state.processed_data)} 个月份的数据")
            
            # 显示已加载的月份
            months = list(st.session_state.processed_data.keys())
            st.sidebar.write("已加载月份:")
            for month in sorted(months):
                record_count = len(st.session_state.processed_data[month])
                st.sidebar.write(f"- {month}: {record_count} 条记录")
            
            # 清除数据按钮
            if st.sidebar.button("🗑️ 清除所有数据"):
                st.session_state.processed_data = {}
                st.session_state.analysis_results = {}
                st.session_state.current_month = None
                st.rerun()
        else:
            st.sidebar.info("请先上传数据文件")
        
        # 分析配置
        st.sidebar.markdown("### ⚙️ 分析配置")
        
        # 选择当前分析月份
        if st.session_state.processed_data:
            months = sorted(st.session_state.processed_data.keys())
            current_month = st.sidebar.selectbox(
                "选择当前分析月份",
                months,
                index=len(months)-1 if months else 0
            )
            st.session_state.current_month = current_month
            
            # 更新列信息和层级数据
            if current_month and current_month in st.session_state.processed_data:
                current_data = st.session_state.processed_data[current_month]
                
                # 分析列信息
                if current_month not in st.session_state.column_info:
                    st.session_state.column_info[current_month] = self.column_analyzer.get_column_info(current_data)
                
                # 获取可用指标
                available_metrics = self.column_analyzer.get_available_metrics(current_data)
                
                # 数值指标选择
                numeric_metrics = available_metrics.get('numeric', [])
                st.session_state.selected_metrics = st.sidebar.multiselect(
                    "选择数值指标",
                    numeric_metrics,
                    default=numeric_metrics[:3] if len(numeric_metrics) >= 3 else numeric_metrics
                )
                
                # 分类指标选择
                categorical_metrics = available_metrics.get('categorical', [])
                st.session_state.selected_categories = st.sidebar.multiselect(
                    "选择分类指标",
                    categorical_metrics,
                    default=categorical_metrics[:2] if len(categorical_metrics) >= 2 else categorical_metrics
                )
        
        # 层级筛选
        self.render_hierarchical_filters()
        
        # 异常检测方法
        st.session_state.anomaly_method = st.sidebar.selectbox(
            "异常检测方法",
            ["statistical", "isolation_forest", "business_rules"],
            format_func=lambda x: {
                "statistical": "统计方法",
                "isolation_forest": "孤立森林",
                "business_rules": "业务规则"
            }[x]
        )
    
    def render_hierarchical_filters(self):
        """渲染层级筛选器"""
        if not st.session_state.current_month or st.session_state.current_month not in st.session_state.processed_data:
            return
        
        st.sidebar.markdown("### 🔍 层级筛选")
        
        current_data = st.session_state.processed_data[st.session_state.current_month]
        
        # 科室筛选
        if '科室' in current_data.columns:
            departments = ['全部'] + list(current_data['科室'].dropna().unique())
            selected_dept = st.sidebar.selectbox("选择科室", departments)
            
            if selected_dept != '全部':
                st.session_state.selected_department = selected_dept
                
                # 根据选择的科室筛选数据
                dept_data = current_data[current_data['科室'] == selected_dept]
                
                # 手术类型筛选
                if '出院主要手术描述' in dept_data.columns:
                    surgeries = ['全部'] + list(dept_data['出院主要手术描述'].dropna().unique())
                    st.session_state.selected_surgery = st.sidebar.selectbox("选择手术类型", surgeries)
                
                # 诊断筛选
                if '出院主要诊断描述' in dept_data.columns:
                    diagnoses = ['全部'] + list(dept_data['出院主要诊断描述'].dropna().unique())
                    st.session_state.selected_diagnosis = st.sidebar.selectbox("选择诊断", diagnoses)
            else:
                st.session_state.selected_department = None
                st.session_state.selected_surgery = None
                st.session_state.selected_diagnosis = None
    
    def render_main_content(self):
        """渲染主内容区域"""
        page = st.session_state.get('current_page', '数据上传')
        
        if page == "数据上传":
            self.render_data_upload_page()
        elif page == "数据概览":
            self.render_data_overview_page()
        elif page == "趋势分析":
            self.render_trend_analysis_page()
        elif page == "异常检测":
            self.render_anomaly_detection_page()
        elif page == "灵活分析面板":
            self.render_flexible_analysis_page()
        elif page == "月度平均对比":
            self.render_monthly_average_page()
        elif page == "高级异常筛选":
            self.render_advanced_anomaly_page()
        elif page == "报告生成":
            self.render_report_generation_page()
    
    def render_data_upload_page(self):
        """渲染数据上传页面"""
        st.markdown("## 📤 数据上传")
        
        # 显示缓存数据
        self._render_cached_data_section()
        
        st.markdown("---")
        
        # 上传说明
        with st.expander("📋 使用说明", expanded=False):
            st.markdown("""
            **支持的文件格式**: Excel (.xlsx, .xls)
            
            **文件要求**:
            - 文件应包含医院手术耗材统计数据
            - 建议文件名包含日期信息（如：2025-07）
            - 数据格式应与模板一致
            
            **操作步骤**:
            1. 选择要上传的Excel文件
            2. 点击"处理数据"按钮
            3. 数据自动保存到缓存
            4. 下次启动自动加载
            """)
        
        # 文件上传区域
        st.markdown("### 📤 上传新数据")
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "选择Excel文件",
            type=['xlsx', 'xls'],
            accept_multiple_files=True,
            help="可以同时上传多个月份的数据文件"
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        if uploaded_files:
            st.success(f"已选择 {len(uploaded_files)} 个文件")
            
            # 显示文件列表
            for file in uploaded_files:
                st.write(f"📄 {file.name} ({file.size} bytes)")
            
            # 处理数据按钮
            if st.button("🔄 处理数据", type="primary"):
                self.process_uploaded_files(uploaded_files)
    
    def process_uploaded_files(self, uploaded_files):
        """处理上传的文件"""
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            for i, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"正在处理文件: {uploaded_file.name}")
                
                # 保存临时文件（跨平台兼容）
                import tempfile
                temp_dir = tempfile.gettempdir()
                temp_path = os.path.join(temp_dir, uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # 处理数据
                try:
                    processed_data = self.data_processor.process_single_file(temp_path)
                    
                    # 获取月份信息
                    if '数据月份' in processed_data.columns:
                        month = processed_data['数据月份'].iloc[0]
                    else:
                        # 从文件名提取月份
                        month = uploaded_file.name.split('.')[0]
                    
                    # 存储处理结果
                    st.session_state.processed_data[month] = processed_data
                    self.analysis_engine.add_monthly_data(month, processed_data)
                    
                    # 保存到缓存
                    self.cache_manager.save_data(month, processed_data, temp_path)
                    
                    st.success(f"✅ {uploaded_file.name} 处理完成 ({month}) - 已保存到缓存")
                    
                except Exception as e:
                    st.error(f"❌ 处理文件 {uploaded_file.name} 失败: {str(e)}")
                
                # 清理临时文件
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                
                # 更新进度
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            status_text.text("数据处理完成！")
            
            # 显示处理结果摘要
            if st.session_state.processed_data:
                summary = self.data_processor.get_data_summary()
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("处理文件数", summary.get('处理文件数量', 0))
                with col2:
                    st.metric("总记录数", summary.get('总记录数', 0))
                with col3:
                    st.metric("科室数量", summary.get('科室数量', 0))
                with col4:
                    st.metric("诊断类型", summary.get('诊断类型数量', 0))
                
                st.balloons()
        
        except Exception as e:
            st.error(f"处理过程中发生错误: {str(e)}")
    
    def render_data_overview_page(self):
        """渲染数据概览页面"""
        st.markdown("## 📊 数据概览")
        
        if not st.session_state.processed_data:
            st.warning("请先上传数据文件")
            return
        
        # 选择要查看的月份
        months = sorted(st.session_state.processed_data.keys())
        selected_month = st.selectbox("选择查看月份", months)
        
        if selected_month:
            data = st.session_state.processed_data[selected_month]
            
            # 基础统计信息
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("总记录数", len(data))
            with col2:
                unique_depts = data['科室'].nunique() if '科室' in data.columns else 0
                st.metric("科室数量", unique_depts)
            with col3:
                unique_diagnosis = data['出院主要诊断描述'].nunique() if '出院主要诊断描述' in data.columns else 0
                st.metric("诊断类型", unique_diagnosis)
            with col4:
                unique_surgery = data['出院主要手术描述'].nunique() if '出院主要手术描述' in data.columns else 0
                st.metric("手术类型", unique_surgery)
            
            # 数据预览
            st.markdown("### 📋 数据预览")
            st.dataframe(data.head(20), use_container_width=True)
            
            # 数据质量检查
            st.markdown("### 🔍 数据质量检查")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**缺失值统计**")
                missing_data = data.isnull().sum()
                missing_df = pd.DataFrame({
                    '列名': missing_data.index,
                    '缺失数量': missing_data.values,
                    '缺失比例%': (missing_data.values / len(data) * 100).round(2)
                })
                st.dataframe(missing_df[missing_df['缺失数量'] > 0])
            
            with col2:
                st.markdown("**数值列统计**")
                numeric_cols = data.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    st.dataframe(data[numeric_cols].describe())
    
    def render_trend_analysis_page(self):
        """渲染趋势分析页面（增强版）"""
        st.markdown("## 📈 趋势分析")
        
        if len(st.session_state.processed_data) < 2:
            st.warning("趋势分析需要至少2个月份的数据")
            return
        
        # 获取样本数据
        sample_data = list(st.session_state.processed_data.values())[0]
        
        # 自动识别可用的分类列
        categorical_cols = self.enhanced_trend_analyzer.get_categorical_columns(sample_data)
        
        # 配置区域
        st.markdown("### ⚙️ 趋势分析配置")
        
        # 动态生成筛选条件（全关联）
        st.markdown("#### 📋 筛选条件（自动识别，全关联）")
        
        # 初始化筛选状态
        if 'trend_filters' not in st.session_state:
            st.session_state.trend_filters = {}
        
        filters = {}
        
        if categorical_cols:
            col_names = list(categorical_cols.keys())
            filter_columns = st.columns(min(len(col_names), 4))
            
            # 第一轮：收集已选择的筛选条件
            temp_selections = {}
            for col_name in col_names:
                if f"trend_filter_{col_name}" in st.session_state:
                    val = st.session_state[f"trend_filter_{col_name}"]
                    if val != '全部':
                        temp_selections[col_name] = val
            
            # 第二轮：根据其他已选条件计算每个字段的可用选项
            for idx, col_name in enumerate(col_names):
                with filter_columns[idx % len(filter_columns)]:
                    # 根据其他筛选条件（不包括当前字段）筛选数据
                    temp_data = sample_data.copy()
                    for other_col, other_val in temp_selections.items():
                        if other_col != col_name and other_col in temp_data.columns:
                            temp_data = temp_data[temp_data[other_col] == other_val]
                    
                    # 获取当前字段的可用选项
                    available_options = sorted(temp_data[col_name].dropna().unique().tolist())
                    
                    options = ['全部'] + available_options
                    selected = st.selectbox(
                        f"选择{col_name}", 
                        options, 
                        key=f"trend_filter_{col_name}"
                    )
                    
                    if selected != '全部':
                        filters[col_name] = selected
        else:
            st.info("未检测到可用的筛选字段")
        
        # 其他配置
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # 是否显示原始数据点
            show_points = st.checkbox("显示原始数据点（离散点状）", value=False)
        
        with col2:
            # 字体大小选择
            font_size = st.selectbox(
                "图表字体大小",
                options=[8, 10, 12, 14, 16, 18, 20],
                index=2,  # 默认12
                key="trend_font_size"
            )
        
        with col3:
            # 显示已应用的筛选条件数
            if filters:
                st.info(f"🔍 已应用 {len(filters)} 个筛选条件")
        
        # 指标选择
        if st.session_state.processed_data:
            available_metrics = self.column_analyzer.get_available_metrics(sample_data)
            numeric_metrics = available_metrics.get('numeric', [])
            
            selected_metrics = st.multiselect(
                "选择分析指标",
                numeric_metrics,
                default=numeric_metrics[:3] if len(numeric_metrics) >= 3 else numeric_metrics,
                key="trend_metrics"
            )
        
        # 执行分析
        if st.button("📊 生成趋势分析", type="primary"):
            if not selected_metrics:
                st.warning("请至少选择一个指标")
                return
            
            with st.spinner("正在生成趋势分析..."):
                # 执行趋势分析
                trend_result = self.enhanced_trend_analyzer.analyze_trends_with_filters(
                    st.session_state.processed_data,
                    selected_metrics,
                    filters if filters else None,
                    show_individual_points=show_points
                )
                
                if 'error' in trend_result:
                    st.error(trend_result['error'])
                    return
                
                # 显示筛选信息
                if filters:
                    filter_info = ' | '.join([f'{k}: {v}' for k, v in filters.items()])
                    st.info(f"🔍 筛选条件: {filter_info}")
                st.info(f"📊 符合条件的数据: {trend_result['data_count']} 条记录")
                
                # 获取聚合数据
                aggregated_data = trend_result['aggregated']
                
                # 创建趋势图
                st.markdown("### 📈 趋势图表")
                st.info(f"💡 已为 {len(selected_metrics)} 个指标分别创建独立图表，纵坐标显示具体指标名称")
                
                # 构建标题前缀
                if filters:
                    title_prefix = " | ".join([f"{k}:{v}" for k, v in filters.items()]) + " - "
                else:
                    title_prefix = "全部数据 - "
                
                # 为每个指标创建单独的图表
                charts = self.enhanced_trend_analyzer.create_multi_scale_trend_charts(
                    aggregated_data,
                    selected_metrics,
                    trend_result['individual_points'] if show_points else None,
                    title_prefix=title_prefix,
                    font_size=font_size
                )
                
                for idx, chart in enumerate(charts):
                    st.plotly_chart(chart, use_container_width=True)
                    
                    # 每2个图表之间添加分隔
                    if (idx + 1) % 2 == 0 and (idx + 1) < len(charts):
                        st.markdown("---")
                
                # 显示趋势数据表
                st.markdown("### 📊 趋势数据表")
                st.dataframe(aggregated_data, use_container_width=True)
                
                # 计算环比增长率
                if len(aggregated_data) >= 2:
                    st.markdown("### 📊 环比增长率")
                    growth_data = []
                    
                    for i in range(1, len(aggregated_data)):
                        current = aggregated_data.iloc[i]
                        previous = aggregated_data.iloc[i-1]
                        
                        growth_row = {'对比期间': f"{previous['月份']} → {current['月份']}"}
                        
                        for metric in selected_metrics:
                            avg_col = f'{metric}_平均'
                            if avg_col in current and avg_col in previous:
                                if previous[avg_col] != 0 and pd.notna(previous[avg_col]) and pd.notna(current[avg_col]):
                                    growth_rate = ((current[avg_col] - previous[avg_col]) / previous[avg_col]) * 100
                                    growth_row[f'{metric}_增长率%'] = round(growth_rate, 2)
                        
                        growth_data.append(growth_row)
                    
                    if growth_data:
                        growth_df = pd.DataFrame(growth_data)
                        st.dataframe(growth_df, use_container_width=True)
                
                # 导出功能
                st.markdown("### 💾 导出趋势分析")
                export_data = {
                    '趋势汇总': aggregated_data,
                    '环比增长率': growth_df if 'growth_df' in locals() else pd.DataFrame()
                }
                
                if show_points and trend_result['individual_points'] is not None:
                    export_data['原始数据点'] = trend_result['individual_points']
                
                # 构建文件名
                filter_str = "_".join([f"{k}_{v}" for k, v in filters.items()]) if filters else "全部数据"
                file_name = f"趋势分析_{filter_str}_{datetime.now().strftime('%Y%m%d')}.xlsx"
                
                excel_data = self.data_exporter.export_to_excel(export_data)
                st.download_button(
                    label="📥 下载趋势分析报告",
                    data=excel_data.getvalue(),
                    file_name=file_name,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
    
    def render_anomaly_detection_page(self):
        """渲染异常检测页面"""
        st.markdown("## 🚨 异常检测")
        
        if not st.session_state.current_month:
            st.warning("请先选择要分析的月份")
            return
        
        current_data = st.session_state.processed_data[st.session_state.current_month]
        
        # 执行异常检测
        if st.button("🔍 执行异常检测", type="primary"):
            with st.spinner("正在检测异常..."):
                anomalies = self.analysis_engine.anomaly_detector.detect_anomalies(
                    current_data,
                    method=st.session_state.anomaly_method,
                    metrics=st.session_state.selected_metrics
                )
                
                st.session_state.analysis_results['anomalies'] = anomalies
        
        # 显示异常检测结果
        if 'anomalies' in st.session_state.analysis_results:
            anomalies = st.session_state.analysis_results['anomalies']
            
            if len(anomalies) > 0:
                st.success(f"检测到 {len(anomalies)} 个异常数据点")
                
                # 异常汇总图
                summary_fig = self.anomaly_visualizer.create_anomaly_summary_chart(anomalies)
                st.plotly_chart(summary_fig, use_container_width=True)
                
                # 异常详情表
                st.markdown("### 📋 异常详情")
                st.dataframe(anomalies, use_container_width=True)
                
                # 为每个异常指标创建可视化
                unique_metrics = anomalies['异常指标'].unique()
                for metric in unique_metrics:
                    if metric in current_data.columns:
                        metric_anomalies = anomalies[anomalies['异常指标'] == metric]
                        
                        fig = self.anomaly_visualizer.visualize_anomalies(
                            current_data, metric_anomalies, metric,
                            title=f"{metric} 异常检测结果"
                        )
                        st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("未检测到异常数据")
    
    def render_comparison_analysis_page(self):
        """渲染对比分析页面"""
        st.markdown("## 🔄 对比分析")
        
        if len(st.session_state.processed_data) < 2:
            st.warning("对比分析需要至少2个月份的数据")
            return
        
        months = sorted(st.session_state.processed_data.keys())
        
        # 选择对比月份
        col1, col2 = st.columns(2)
        with col1:
            current_month = st.selectbox("当前月份", months, index=len(months)-1)
        with col2:
            previous_month = st.selectbox("对比月份", months, index=len(months)-2 if len(months) > 1 else 0)
        
        if current_month != previous_month:
            # 执行对比分析
            if st.button("📊 执行对比分析", type="primary"):
                with st.spinner("正在进行对比分析..."):
                    # 环比分析
                    mom_results = self.analysis_engine.time_analyzer.calculate_month_over_month(
                        current_month, previous_month, st.session_state.selected_metrics
                    )
                    
                    st.session_state.analysis_results['comparison'] = mom_results
            
            # 显示对比结果
            if 'comparison' in st.session_state.analysis_results:
                comparison_results = st.session_state.analysis_results['comparison']
                
                if not comparison_results.empty:
                    st.success("对比分析完成")
                    
                    # 显示对比数据表
                    st.markdown("### 📊 环比分析结果")
                    st.dataframe(comparison_results.head(20), use_container_width=True)
                    
                    # 创建对比图表
                    growth_cols = [col for col in comparison_results.columns if '增长率%' in col]
                    if growth_cols:
                        # 取前15个项目进行可视化
                        top_items = comparison_results.head(15)
                        
                        for growth_col in growth_cols[:2]:  # 最多显示2个指标
                            metric_name = growth_col.replace('_增长率%', '')
                            
                            fig = go.Figure(data=[
                                go.Bar(
                                    x=top_items['诊断手术组合'],
                                    y=top_items[growth_col],
                                    marker_color=[
                                        '#2ca02c' if x >= 0 else '#d62728'
                                        for x in top_items[growth_col]
                                    ],
                                    text=[f"{x:.1f}%" for x in top_items[growth_col]],
                                    textposition='auto'
                                )
                            ])
                            
                            fig.update_layout(
                                title=f"{metric_name} 环比增长率 ({previous_month} → {current_month})",
                                xaxis_title="诊断手术组合",
                                yaxis_title="增长率%",
                                xaxis_tickangle=-45
                            )
                            
                            st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("没有找到可对比的数据")
    
    def render_report_generation_page(self):
        """渲染报告生成页面"""
        st.markdown("## 📄 报告生成")
        
        if not st.session_state.current_month:
            st.warning("请先选择要生成报告的月份")
            return
        
        current_data = st.session_state.processed_data[st.session_state.current_month]
        
        # 生成综合分析报告
        if st.button("📊 生成综合分析报告", type="primary"):
            with st.spinner("正在生成报告..."):
                # 执行综合分析
                analysis_config = {
                    'anomaly_detection': True,
                    'department_comparison': True,
                    'cross_department': True,
                    'diagnosis_surgery_comparison': True,
                    'anomaly_method': st.session_state.anomaly_method,
                    'metrics': st.session_state.selected_metrics,
                    'top_n': 20
                }
                
                comprehensive_results = self.analysis_engine.comprehensive_analysis(
                    current_data, analysis_config
                )
                
                st.session_state.analysis_results.update(comprehensive_results)
        
        # 显示报告内容
        if st.session_state.analysis_results:
            # 生成汇总报告
            summary_report = self.report_generator.generate_summary_report(
                current_data, st.session_state.analysis_results
            )
            
            # 显示关键指标
            st.markdown("### 📊 关键指标汇总")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("总记录数", summary_report.get('总记录数', 0))
            with col2:
                st.metric("异常数量", summary_report.get('异常数量', 0))
            with col3:
                st.metric("异常比例", f"{summary_report.get('异常比例', 0):.2f}%")
            with col4:
                st.metric("跨科室项目", summary_report.get('跨科室项目数量', 0))
            
            # 创建综合仪表板
            dashboard_charts = self.dashboard_builder.create_overview_dashboard(
                current_data, st.session_state.analysis_results
            )
            
            # 显示各种图表
            for chart_name, chart_fig in dashboard_charts.items():
                st.plotly_chart(chart_fig, use_container_width=True)
            
            # 导出功能
            st.markdown("### 💾 导出报告")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("📊 导出数据表格"):
                    # 创建Excel文件
                    output = io.BytesIO()
                    with pd.ExcelWriter(output, engine='openpyxl') as writer:
                        current_data.to_excel(writer, sheet_name='原始数据', index=False)
                        
                        if 'anomalies' in st.session_state.analysis_results:
                            st.session_state.analysis_results['anomalies'].to_excel(
                                writer, sheet_name='异常数据', index=False
                            )
                        
                        if 'department_comparison' in st.session_state.analysis_results:
                            st.session_state.analysis_results['department_comparison'].to_excel(
                                writer, sheet_name='科室对比', index=False
                            )
                    
                    output.seek(0)
                    
                    st.download_button(
                        label="📥 下载Excel报告",
                        data=output.getvalue(),
                        file_name=f"医院耗材分析报告_{st.session_state.current_month}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
            
            with col2:
                if st.button("📋 生成文字报告"):
                    report_text = self.generate_text_report(summary_report, current_data)
                    st.text_area("报告内容", report_text, height=300)
    
    def render_flexible_analysis_page(self):
        """渲染灵活分析面板页面"""
        st.markdown("## 🔧 灵活分析面板")
        
        if not st.session_state.current_month:
            st.warning("请先选择要分析的月份")
            return
        
        current_data = st.session_state.processed_data[st.session_state.current_month]
        
        # 获取可用指标
        available_metrics = self.column_analyzer.get_available_metrics(current_data)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 聚合配置")
            
            # 分组字段选择
            group_options = available_metrics.get('categorical', [])
            selected_groups = st.multiselect(
                "选择分组字段",
                group_options,
                default=group_options[:2] if len(group_options) >= 2 else group_options
            )
            
            # 聚合指标选择
            numeric_options = available_metrics.get('numeric', [])
            selected_numeric = st.multiselect(
                "选择聚合指标",
                numeric_options,
                default=numeric_options[:3] if len(numeric_options) >= 3 else numeric_options
            )
            
            # 聚合函数选择
            agg_functions = ['sum', 'mean', 'median', 'count', 'min', 'max', 'std']
            selected_agg = st.selectbox("选择聚合函数", agg_functions, index=1)
        
        with col2:
            st.markdown("### 🔍 筛选条件")
            
            # 构建筛选条件
            filters = {}
            
            # 科室筛选
            if hasattr(st.session_state, 'selected_department') and st.session_state.selected_department:
                filters['科室'] = st.session_state.selected_department
                st.info(f"已选择科室: {st.session_state.selected_department}")
            
            # 手术筛选
            if hasattr(st.session_state, 'selected_surgery') and st.session_state.selected_surgery and st.session_state.selected_surgery != '全部':
                filters['出院主要手术描述'] = st.session_state.selected_surgery
                st.info(f"已选择手术: {st.session_state.selected_surgery}")
            
            # 诊断筛选
            if hasattr(st.session_state, 'selected_diagnosis') and st.session_state.selected_diagnosis and st.session_state.selected_diagnosis != '全部':
                filters['出院主要诊断描述'] = st.session_state.selected_diagnosis
                st.info(f"已选择诊断: {st.session_state.selected_diagnosis}")
        
        # 执行分析
        if st.button("🔄 执行分析", type="primary", key="execute_flexible_analysis"):
            if not selected_groups:
                st.warning("请至少选择一个分组字段")
                return
            
            if not selected_numeric:
                st.warning("请至少选择一个聚合指标")
                return
            
            with st.spinner("正在进行数据聚合..."):
                # 构建聚合配置
                metrics_config = {metric: selected_agg for metric in selected_numeric}
                
                # 执行聚合
                result = self.flexible_aggregator.aggregate_data(
                    current_data, selected_groups, metrics_config, filters
                )
                
                if not result.empty:
                    st.success(f"聚合完成！生成 {len(result)} 行结果")
                    
                    # 显示筛选信息
                    if filters:
                        st.info(f"🔍 已应用筛选: {' | '.join([f'{k}: {v}' for k, v in filters.items()])}")
                    
                    # 显示结果
                    st.markdown("### 📊 聚合结果")
                    st.dataframe(result, use_container_width=True)
                    
                    # 创建可视化
                    st.markdown("### 📊 可视化图表")
                    
                    # 分析量级差异
                    result_cols = [col for col in result.columns if col not in selected_groups]
                    if result_cols:
                        # 检查数值范围
                        numeric_cols = result[result_cols].select_dtypes(include=[np.number]).columns
                        
                        if len(numeric_cols) > 0:
                            # 计算量级
                            col_means = {}
                            for col in numeric_cols:
                                mean_val = result[col].mean()
                                if pd.notna(mean_val) and mean_val > 0:
                                    col_means[col] = mean_val
                            
                            if col_means:
                                max_mean = max(col_means.values())
                                min_mean = min(col_means.values())
                                
                                if max_mean / min_mean > 100:
                                    st.info("💡 检测到指标量级差异较大，已分为多个图表展示")
                                    
                                    # 分组显示
                                    high_scale = [col for col, val in col_means.items() if val > max_mean / 10]
                                    low_scale = [col for col, val in col_means.items() if val <= max_mean / 10]
                                    
                                    if high_scale and len(selected_groups) == 1:
                                        fig1 = self.chart_generator.create_comparison_chart(
                                            result.head(20), 
                                            selected_groups[0], 
                                            high_scale[:3],
                                            title=f"高量级指标 - {selected_agg.upper()}",
                                            chart_type="horizontal_bar"
                                        )
                                        st.plotly_chart(fig1, use_container_width=True)
                                    
                                    if low_scale and len(selected_groups) == 1:
                                        fig2 = self.chart_generator.create_comparison_chart(
                                            result.head(20), 
                                            selected_groups[0], 
                                            low_scale[:3],
                                            title=f"低量级指标 - {selected_agg.upper()}",
                                            chart_type="horizontal_bar"
                                        )
                                        st.plotly_chart(fig2, use_container_width=True)
                                else:
                                    # 量级相近，放在一起
                                    if len(selected_groups) == 1:
                                        fig = self.chart_generator.create_comparison_chart(
                                            result.head(20), 
                                            selected_groups[0], 
                                            list(numeric_cols[:3]),
                                            title=f"{selected_agg.upper()} 聚合分析",
                                            chart_type="horizontal_bar"
                                        )
                                        st.plotly_chart(fig, use_container_width=True)
                    
                    # 导出功能
                    st.markdown("### 💾 导出分析结果")
                    excel_data = self.data_exporter.export_to_excel(result, "聚合分析结果")
                    st.download_button(
                        label="📥 下载Excel文件",
                        data=excel_data.getvalue(),
                        file_name=f"聚合分析_{st.session_state.current_month}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key="download_flexible_analysis"
                    )
                else:
                    st.warning("没有找到符合条件的数据，请检查筛选条件或数据")
    
    def render_monthly_average_page(self):
        """渲染月度平均对比页面"""
        st.markdown("## 📈 月度平均对比")
        
        if len(st.session_state.processed_data) < 2:
            st.warning("月度对比需要至少2个月份的数据")
            return
        
        # 选择对比指标
        if st.session_state.processed_data:
            sample_data = list(st.session_state.processed_data.values())[0]
            available_metrics = self.column_analyzer.get_available_metrics(sample_data)
            numeric_metrics = available_metrics.get('numeric', [])
            
            selected_metrics = st.multiselect(
                "选择对比指标",
                numeric_metrics,
                default=numeric_metrics[:4] if len(numeric_metrics) >= 4 else numeric_metrics
            )
            
            # 选择分组方式
            categorical_metrics = available_metrics.get('categorical', [])
            group_by_option = st.selectbox(
                "选择分组方式",
                ["无分组"] + categorical_metrics
            )
            
            group_by = None if group_by_option == "无分组" else [group_by_option]
        
        if st.button("📊 生成月度对比", type="primary"):
            if selected_metrics:
                with st.spinner("正在生成月度对比..."):
                    # 执行月度对比
                    comparison_result = self.monthly_comparator.compare_monthly_averages(
                        st.session_state.processed_data,
                        selected_metrics,
                        group_by
                    )
                    
                    if not comparison_result.empty:
                        st.success("月度对比生成完成！")
                        
                        # 显示对比结果
                        st.markdown("### 📊 月度对比结果")
                        st.dataframe(comparison_result, use_container_width=True)
                        
                        # 创建趋势图
                        if group_by is None:
                            # 无分组的情况，创建趋势图
                            trend_cols = [col for col in comparison_result.columns if col != '月份']
                            
                            if trend_cols:
                                fig = self.chart_generator.create_trend_chart(
                                    comparison_result, '月份', trend_cols[:4],
                                    title="月度平均值趋势对比"
                                )
                                st.plotly_chart(fig, use_container_width=True)
                        
                        # 导出功能
                        if st.button("📥 导出对比结果"):
                            excel_data = self.data_exporter.export_to_excel(comparison_result, "月度对比")
                            st.download_button(
                                label="下载Excel文件",
                                data=excel_data.getvalue(),
                                file_name="月度平均对比.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                            )
                    else:
                        st.warning("无法生成对比结果，请检查数据")
            else:
                st.warning("请选择要对比的指标")
    
    def render_advanced_anomaly_page(self):
        """渲染高级异常筛选页面"""
        st.markdown("## 🚨 高级异常筛选")
        
        if not st.session_state.current_month:
            st.warning("请先选择要分析的月份")
            return
        
        current_data = st.session_state.processed_data[st.session_state.current_month]
        available_metrics = self.column_analyzer.get_available_metrics(current_data)
        numeric_metrics = available_metrics.get('numeric', [])
        
        st.markdown("### 🔧 筛选条件配置")
        
        # 动态添加筛选条件
        if 'anomaly_conditions' not in st.session_state:
            st.session_state.anomaly_conditions = []
        
        # 添加新条件
        with st.expander("➕ 添加筛选条件", expanded=True):
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                condition_column = st.selectbox("选择指标", numeric_metrics, key="new_condition_column")
            
            with col2:
                condition_operator = st.selectbox(
                    "选择操作符", 
                    [">", "<", ">=", "<=", "==", "!="],
                    key="new_condition_operator"
                )
            
            with col3:
                reference_type = st.selectbox(
                    "参考类型",
                    ["absolute", "percentage", "percentile"],
                    format_func=lambda x: {
                        "absolute": "绝对值",
                        "percentage": "百分比",
                        "percentile": "分位数"
                    }[x],
                    key="new_reference_type"
                )
            
            with col4:
                condition_value = st.number_input("参考值", value=120.0, key="new_condition_value")
            
            # 参考月份选择
            if reference_type in ["percentage", "percentile"]:
                available_months = list(st.session_state.processed_data.keys())
                reference_months = st.multiselect(
                    "选择参考月份（用于计算平均值/分位数）",
                    available_months,
                    default=available_months[:3] if len(available_months) >= 3 else available_months,
                    key="new_reference_months"
                )
            else:
                reference_months = []
            
            # 分组选择
            categorical_metrics = available_metrics.get('categorical', [])
            group_by = st.multiselect(
                "按组计算参考值（可选）",
                categorical_metrics,
                key="new_group_by"
            )
            
            if st.button("➕ 添加条件"):
                new_condition = {
                    'column': condition_column,
                    'operator': condition_operator,
                    'value': condition_value,
                    'reference_type': reference_type,
                    'reference_months': reference_months,
                    'group_by': group_by
                }
                st.session_state.anomaly_conditions.append(new_condition)
                st.success("条件已添加！")
                st.rerun()
        
        # 显示当前条件
        if st.session_state.anomaly_conditions:
            st.markdown("### 📋 当前筛选条件")
            
            for i, condition in enumerate(st.session_state.anomaly_conditions):
                with st.expander(f"条件 {i+1}: {condition['column']} {condition['operator']} {condition['value']}"):
                    st.json(condition)
                    if st.button(f"🗑️ 删除条件 {i+1}", key=f"delete_{i}"):
                        st.session_state.anomaly_conditions.pop(i)
                        st.rerun()
            
            # 执行筛选
            if st.button("🔍 执行高级筛选", type="primary"):
                with st.spinner("正在执行高级筛选..."):
                    # 应用所有筛选条件
                    filtered_data = self.advanced_anomaly_filter.filter_anomalies(
                        current_data, st.session_state.anomaly_conditions
                    )
                    
                    if not filtered_data.empty:
                        st.success(f"筛选完成！找到 {len(filtered_data)} 个符合条件的病例")
                        
                        # 显示筛选结果
                        st.markdown("### 📊 筛选结果")
                        st.dataframe(filtered_data, use_container_width=True)
                        
                        # 统计信息
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("筛选出病例数", len(filtered_data))
                        with col2:
                            st.metric("筛选比例", f"{len(filtered_data)/len(current_data)*100:.2f}%")
                        with col3:
                            if '出院人数' in filtered_data.columns:
                                st.metric("涉及患者数", int(filtered_data['出院人数'].sum()))
                        
                        # 导出筛选结果
                        st.markdown("### 💾 导出筛选结果")
                        
                        # 创建详细报告
                        report_data = self.data_exporter.create_analysis_report(
                            current_data,
                            filtered_data,
                            {'筛选条件': st.session_state.anomaly_conditions},
                            {f"条件{i+1}": str(cond) for i, cond in enumerate(st.session_state.anomaly_conditions)}
                        )
                        
                        excel_data = self.data_exporter.export_to_excel(report_data)
                        
                        st.download_button(
                            label="📥 下载筛选报告（Excel）",
                            data=excel_data.getvalue(),
                            file_name=f"高级异常筛选_{st.session_state.current_month}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        )
                    else:
                        st.warning("没有找到符合所有条件的病例")
            
            # 清空所有条件
            if st.button("🗑️ 清空所有条件"):
                st.session_state.anomaly_conditions = []
                st.rerun()
        else:
            st.info("请添加筛选条件")

    def generate_text_report(self, summary_report: dict, data: pd.DataFrame) -> str:
        """生成文字报告"""
        report = f"""
医院手术耗材统计分析报告
=====================================

分析月份: {st.session_state.current_month}
生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

一、基础统计
-----------
- 总记录数: {summary_report.get('总记录数', 0):,}
- 科室数量: {summary_report.get('科室数量', 0)}
- 诊断类型数量: {summary_report.get('诊断类型数量', 0):,}
- 手术类型数量: {summary_report.get('手术类型数量', 0):,}

二、费用统计
-----------
- 总费用: {summary_report.get('总费用', 0):,.2f} 元
- 平均费用: {summary_report.get('平均费用', 0):,.2f} 元
- 总材料费: {summary_report.get('总材料费', 0):,.2f} 元
- 平均材料费: {summary_report.get('平均材料费', 0):,.2f} 元

三、异常检测结果
--------------
- 异常数量: {summary_report.get('异常数量', 0)}
- 异常比例: {summary_report.get('异常比例', 0):.2f}%

四、跨科室分析
-----------
- 跨科室项目数量: {summary_report.get('跨科室项目数量', 0)}

五、建议
-------
1. 关注异常数据点，及时调查原因
2. 对跨科室项目进行统一管理
3. 定期进行月度对比分析
4. 建立预警机制，及时发现异常损耗

报告生成完毕。
        """
        return report


def main():
    """主函数"""
    app = HospitalAnalysisApp()
    app.run()


if __name__ == "__main__":
    main()
