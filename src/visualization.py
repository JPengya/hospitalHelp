#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
医院手术耗材统计可视化模块

主要功能：
1. 趋势图表生成
2. 对比图表生成
3. 异常检测可视化
4. 交互式仪表板
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Union
import logging

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChartGenerator:
    """图表生成器"""
    
    def __init__(self):
        # 定义颜色主题
        self.color_palette = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e', 
            'success': '#2ca02c',
            'danger': '#d62728',
            'warning': '#ff9800',
            'info': '#17a2b8',
            'light': '#f8f9fa',
            'dark': '#343a40'
        }
        
        # 图表配置
        self.chart_config = {
            'font_family': 'Arial Unicode MS',
            'title_font_size': 16,
            'axis_font_size': 12,
            'legend_font_size': 10
        }
    
    def create_trend_chart(self, data: pd.DataFrame, x_col: str, y_cols: List[str],
                          title: str = "趋势图", chart_type: str = "line") -> go.Figure:
        """
        创建趋势图
        
        Args:
            data: 数据
            x_col: X轴列名
            y_cols: Y轴列名列表
            title: 图表标题
            chart_type: 图表类型 ('line', 'bar', 'area')
            
        Returns:
            Plotly图表对象
        """
        fig = go.Figure()
        
        colors = [self.color_palette['primary'], self.color_palette['secondary'], 
                 self.color_palette['success'], self.color_palette['danger']]
        
        for i, y_col in enumerate(y_cols):
            if y_col not in data.columns:
                continue
                
            color = colors[i % len(colors)]
            
            if chart_type == "line":
                fig.add_trace(go.Scatter(
                    x=data[x_col],
                    y=data[y_col],
                    mode='lines+markers',
                    name=y_col,
                    line=dict(color=color, width=2),
                    marker=dict(size=6)
                ))
            elif chart_type == "bar":
                fig.add_trace(go.Bar(
                    x=data[x_col],
                    y=data[y_col],
                    name=y_col,
                    marker_color=color
                ))
            elif chart_type == "area":
                fig.add_trace(go.Scatter(
                    x=data[x_col],
                    y=data[y_col],
                    mode='lines',
                    name=y_col,
                    fill='tonexty' if i > 0 else 'tozeroy',
                    line=dict(color=color)
                ))
        
        fig.update_layout(
            title=dict(text=title, font=dict(size=self.chart_config['title_font_size'])),
            xaxis_title=x_col,
            yaxis_title="数值",
            font=dict(family=self.chart_config['font_family']),
            hovermode='x unified',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        return fig
    
    def create_comparison_chart(self, data: pd.DataFrame, category_col: str, 
                               value_cols: List[str], title: str = "对比图",
                               chart_type: str = "bar") -> go.Figure:
        """
        创建对比图
        
        Args:
            data: 数据
            category_col: 分类列名
            value_cols: 数值列名列表
            title: 图表标题
            chart_type: 图表类型 ('bar', 'horizontal_bar', 'radar')
            
        Returns:
            Plotly图表对象
        """
        if chart_type == "radar":
            return self._create_radar_chart(data, category_col, value_cols, title)
        
        fig = go.Figure()
        
        colors = [self.color_palette['primary'], self.color_palette['secondary'], 
                 self.color_palette['success'], self.color_palette['danger']]
        
        for i, value_col in enumerate(value_cols):
            if value_col not in data.columns:
                continue
                
            color = colors[i % len(colors)]
            
            if chart_type == "bar":
                fig.add_trace(go.Bar(
                    x=data[category_col],
                    y=data[value_col],
                    name=value_col,
                    marker_color=color
                ))
            elif chart_type == "horizontal_bar":
                fig.add_trace(go.Bar(
                    y=data[category_col],
                    x=data[value_col],
                    name=value_col,
                    orientation='h',
                    marker_color=color
                ))
        
        fig.update_layout(
            title=dict(text=title, font=dict(size=self.chart_config['title_font_size'])),
            font=dict(family=self.chart_config['font_family']),
            barmode='group' if len(value_cols) > 1 else 'relative',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        return fig
    
    def _create_radar_chart(self, data: pd.DataFrame, category_col: str,
                           value_cols: List[str], title: str) -> go.Figure:
        """创建雷达图"""
        fig = go.Figure()
        
        colors = [self.color_palette['primary'], self.color_palette['secondary'], 
                 self.color_palette['success'], self.color_palette['danger']]
        
        for i, category in enumerate(data[category_col].unique()[:4]):  # 最多显示4个类别
            category_data = data[data[category_col] == category]
            
            values = []
            for col in value_cols:
                if col in category_data.columns:
                    values.append(category_data[col].iloc[0] if len(category_data) > 0 else 0)
                else:
                    values.append(0)
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=value_cols,
                fill='toself',
                name=str(category),
                line_color=colors[i % len(colors)]
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, max([data[col].max() for col in value_cols if col in data.columns])]
                )),
            showlegend=True,
            title=dict(text=title, font=dict(size=self.chart_config['title_font_size'])),
            font=dict(family=self.chart_config['font_family'])
        )
        
        return fig
    
    def create_heatmap(self, data: pd.DataFrame, x_col: str, y_col: str, 
                      value_col: str, title: str = "热力图") -> go.Figure:
        """
        创建热力图
        
        Args:
            data: 数据
            x_col: X轴列名
            y_col: Y轴列名
            value_col: 数值列名
            title: 图表标题
            
        Returns:
            Plotly图表对象
        """
        # 创建透视表
        pivot_data = data.pivot_table(values=value_col, index=y_col, columns=x_col, aggfunc='mean')
        
        fig = go.Figure(data=go.Heatmap(
            z=pivot_data.values,
            x=pivot_data.columns,
            y=pivot_data.index,
            colorscale='RdYlBu_r',
            showscale=True,
            hoverongaps=False
        ))
        
        fig.update_layout(
            title=dict(text=title, font=dict(size=self.chart_config['title_font_size'])),
            xaxis_title=x_col,
            yaxis_title=y_col,
            font=dict(family=self.chart_config['font_family'])
        )
        
        return fig
    
    def create_scatter_plot(self, data: pd.DataFrame, x_col: str, y_col: str,
                           size_col: Optional[str] = None, color_col: Optional[str] = None,
                           title: str = "散点图") -> go.Figure:
        """
        创建散点图
        
        Args:
            data: 数据
            x_col: X轴列名
            y_col: Y轴列名
            size_col: 点大小列名
            color_col: 颜色分类列名
            title: 图表标题
            
        Returns:
            Plotly图表对象
        """
        # 处理size列的NaN值
        plot_data = data.copy()
        if size_col and size_col in data.columns:
            # 如果size列有NaN值，用中位数填充
            if plot_data[size_col].isna().any():
                median_val = plot_data[size_col].median()
                if pd.isna(median_val):
                    size_col = None  # 如果全是NaN，就不使用size
                else:
                    plot_data[size_col] = plot_data[size_col].fillna(median_val)
        
        fig = px.scatter(
            plot_data, 
            x=x_col, 
            y=y_col,
            size=size_col if size_col and size_col in plot_data.columns else None,
            color=color_col if color_col and color_col in plot_data.columns else None,
            title=title,
            hover_data=[col for col in ['诊断手术组合', '科室'] if col in plot_data.columns]
        )
        
        fig.update_layout(
            font=dict(family=self.chart_config['font_family']),
            title=dict(font=dict(size=self.chart_config['title_font_size']))
        )
        
        return fig


class AnomalyVisualizer:
    """异常检测可视化器"""
    
    def __init__(self):
        self.chart_generator = ChartGenerator()
    
    def visualize_anomalies(self, data: pd.DataFrame, anomalies: pd.DataFrame,
                           metric: str, title: str = "异常检测结果") -> go.Figure:
        """
        可视化异常检测结果
        
        Args:
            data: 原始数据
            anomalies: 异常检测结果
            metric: 检测的指标
            title: 图表标题
            
        Returns:
            Plotly图表对象
        """
        fig = go.Figure()
        
        # 绘制正常数据点
        normal_data = data[~data.index.isin(anomalies['数据索引'])]
        if len(normal_data) > 0 and metric in normal_data.columns:
            fig.add_trace(go.Scatter(
                x=normal_data.index,
                y=normal_data[metric],
                mode='markers',
                name='正常数据',
                marker=dict(color=self.chart_generator.color_palette['primary'], size=6),
                hovertemplate=f'<b>索引:</b> %{{x}}<br><b>{metric}:</b> %{{y}}<extra></extra>'
            ))
        
        # 绘制异常数据点
        if len(anomalies) > 0:
            anomaly_indices = anomalies['数据索引'].tolist()
            anomaly_values = [data.loc[idx, metric] if idx in data.index and metric in data.columns 
                            else np.nan for idx in anomaly_indices]
            
            fig.add_trace(go.Scatter(
                x=anomaly_indices,
                y=anomaly_values,
                mode='markers',
                name='异常数据',
                marker=dict(color=self.chart_generator.color_palette['danger'], size=10, 
                          symbol='x'),
                hovertemplate=f'<b>索引:</b> %{{x}}<br><b>{metric}:</b> %{{y}}<br><b>异常类型:</b> 统计异常<extra></extra>'
            ))
        
        # 添加统计线（均值和标准差）
        if metric in data.columns:
            mean_val = data[metric].mean()
            std_val = data[metric].std()
            
            fig.add_hline(y=mean_val, line_dash="dash", 
                         line_color=self.chart_generator.color_palette['info'],
                         annotation_text="均值")
            fig.add_hline(y=mean_val + 3*std_val, line_dash="dot",
                         line_color=self.chart_generator.color_palette['warning'],
                         annotation_text="+3σ")
            fig.add_hline(y=mean_val - 3*std_val, line_dash="dot",
                         line_color=self.chart_generator.color_palette['warning'],
                         annotation_text="-3σ")
        
        fig.update_layout(
            title=dict(text=title, font=dict(size=16)),
            xaxis_title="数据索引",
            yaxis_title=metric,
            font=dict(family='Arial Unicode MS'),
            hovermode='closest'
        )
        
        return fig
    
    def create_anomaly_summary_chart(self, anomalies: pd.DataFrame) -> go.Figure:
        """
        创建异常汇总图表
        
        Args:
            anomalies: 异常检测结果
            
        Returns:
            Plotly图表对象
        """
        if len(anomalies) == 0:
            # 创建空图表
            fig = go.Figure()
            fig.add_annotation(
                text="未检测到异常数据",
                xref="paper", yref="paper",
                x=0.5, y=0.5, xanchor='center', yanchor='middle',
                showarrow=False,
                font=dict(size=20, color="gray")
            )
            fig.update_layout(title="异常检测汇总")
            return fig
        
        # 按异常指标统计
        anomaly_counts = anomalies['异常指标'].value_counts()
        
        fig = go.Figure(data=[
            go.Bar(
                x=anomaly_counts.index,
                y=anomaly_counts.values,
                marker_color=self.chart_generator.color_palette['danger'],
                text=anomaly_counts.values,
                textposition='auto'
            )
        ])
        
        fig.update_layout(
            title=dict(text="各指标异常数量统计", font=dict(size=16)),
            xaxis_title="异常指标",
            yaxis_title="异常数量",
            font=dict(family='Arial Unicode MS')
        )
        
        return fig


class DashboardBuilder:
    """仪表板构建器"""
    
    def __init__(self):
        self.chart_generator = ChartGenerator()
        self.anomaly_visualizer = AnomalyVisualizer()
    
    def create_overview_dashboard(self, data: pd.DataFrame, 
                                 analysis_results: Dict) -> Dict[str, go.Figure]:
        """
        创建概览仪表板
        
        Args:
            data: 原始数据
            analysis_results: 分析结果
            
        Returns:
            图表字典
        """
        dashboard_charts = {}
        
        # 1. 关键指标趋势图
        if '月份' in data.columns:
            trend_data = data.groupby('月份').agg({
                '出院人数': 'sum',
                '出院总费用': 'sum',
                '出院总材料费': 'sum'
            }).reset_index()
            
            dashboard_charts['trend'] = self.chart_generator.create_trend_chart(
                trend_data, '月份', ['出院人数', '出院总费用', '出院总材料费'],
                title="关键指标月度趋势"
            )
        
        # 2. 科室对比图
        if 'department_comparison' in analysis_results:
            dept_data = analysis_results['department_comparison']
            if not dept_data.empty and '科室' in dept_data.columns:
                # 取前10个科室
                top_depts = dept_data.head(10)
                value_cols = [col for col in top_depts.columns if '总计' in col][:3]
                
                dashboard_charts['department_comparison'] = self.chart_generator.create_comparison_chart(
                    top_depts, '科室', value_cols,
                    title="科室对比分析（前10名）", chart_type="horizontal_bar"
                )
        
        # 3. 异常检测结果
        if 'anomalies' in analysis_results:
            anomalies = analysis_results['anomalies']
            dashboard_charts['anomaly_summary'] = self.anomaly_visualizer.create_anomaly_summary_chart(anomalies)
        
        # 4. 材料费占比分布
        if '材料占比%' in data.columns:
            fig = go.Figure(data=[go.Histogram(
                x=data['材料占比%'].dropna(),
                nbinsx=30,
                marker_color=self.chart_generator.color_palette['primary'],
                opacity=0.7
            )])
            
            fig.update_layout(
                title=dict(text="材料费占比分布", font=dict(size=16)),
                xaxis_title="材料占比%",
                yaxis_title="频次",
                font=dict(family='Arial Unicode MS')
            )
            
            dashboard_charts['material_ratio_distribution'] = fig
        
        # 5. 跨科室分析
        if 'cross_department' in analysis_results:
            cross_dept = analysis_results['cross_department']
            if not cross_dept.empty:
                # 取前15个跨科室项目
                top_cross = cross_dept.head(15)
                
                dashboard_charts['cross_department'] = self.chart_generator.create_scatter_plot(
                    top_cross, '涉及科室数', '总出院人数',
                    size_col='总材料费', title="跨科室诊断手术分析"
                )
        
        return dashboard_charts
    
    def create_comparison_dashboard(self, current_data: pd.DataFrame, 
                                  previous_data: pd.DataFrame,
                                  comparison_results: pd.DataFrame) -> Dict[str, go.Figure]:
        """
        创建对比分析仪表板
        
        Args:
            current_data: 当前月份数据
            previous_data: 对比月份数据
            comparison_results: 对比分析结果
            
        Returns:
            图表字典
        """
        dashboard_charts = {}
        
        # 1. 环比增长率图表
        if not comparison_results.empty:
            # 筛选有效的增长率数据
            growth_cols = [col for col in comparison_results.columns if '增长率%' in col]
            if growth_cols:
                # 取前20个项目
                top_items = comparison_results.head(20)
                
                for growth_col in growth_cols[:3]:  # 最多显示3个指标
                    metric_name = growth_col.replace('_增长率%', '')
                    
                    fig = go.Figure(data=[
                        go.Bar(
                            x=top_items['诊断手术组合'],
                            y=top_items[growth_col],
                            marker_color=[
                                self.chart_generator.color_palette['success'] if x >= 0 
                                else self.chart_generator.color_palette['danger']
                                for x in top_items[growth_col]
                            ],
                            text=[f"{x:.1f}%" for x in top_items[growth_col]],
                            textposition='auto'
                        )
                    ])
                    
                    fig.update_layout(
                        title=dict(text=f"{metric_name} 环比增长率", font=dict(size=16)),
                        xaxis_title="诊断手术组合",
                        yaxis_title="增长率%",
                        font=dict(family='Arial Unicode MS'),
                        xaxis_tickangle=-45
                    )
                    
                    dashboard_charts[f'{metric_name}_growth'] = fig
        
        return dashboard_charts


class ReportGenerator:
    """报告生成器"""
    
    def __init__(self):
        self.chart_generator = ChartGenerator()
    
    def generate_summary_report(self, data: pd.DataFrame, 
                               analysis_results: Dict) -> Dict[str, Union[str, int, float]]:
        """
        生成汇总报告
        
        Args:
            data: 数据
            analysis_results: 分析结果
            
        Returns:
            报告数据字典
        """
        report = {}
        
        # 基础统计
        report['总记录数'] = len(data)
        report['科室数量'] = data['科室'].nunique() if '科室' in data.columns else 0
        report['诊断类型数量'] = data['出院主要诊断描述'].nunique() if '出院主要诊断描述' in data.columns else 0
        report['手术类型数量'] = data['出院主要手术描述'].nunique() if '出院主要手术描述' in data.columns else 0
        
        # 费用统计
        if '出院总费用' in data.columns:
            report['总费用'] = data['出院总费用'].sum()
            report['平均费用'] = data['出院总费用'].mean()
        
        if '出院总材料费' in data.columns:
            report['总材料费'] = data['出院总材料费'].sum()
            report['平均材料费'] = data['出院总材料费'].mean()
        
        # 异常统计
        if 'anomalies' in analysis_results:
            anomalies = analysis_results['anomalies']
            report['异常数量'] = len(anomalies)
            report['异常比例'] = (len(anomalies) / len(data) * 100) if len(data) > 0 else 0
        
        # 跨科室统计
        if 'cross_department' in analysis_results:
            cross_dept = analysis_results['cross_department']
            report['跨科室项目数量'] = len(cross_dept)
        
        return report


# 使用示例
if __name__ == "__main__":
    logger.info("可视化模块加载完成")
    
    # 创建图表生成器
    chart_gen = ChartGenerator()
    
    # 示例数据
    sample_data = pd.DataFrame({
        '月份': ['2025-01', '2025-02', '2025-03', '2025-04'],
        '出院人数': [100, 120, 110, 130],
        '出院总费用': [50000, 60000, 55000, 65000],
        '出院总材料费': [15000, 18000, 16500, 19500]
    })
    
    # 创建趋势图
    trend_fig = chart_gen.create_trend_chart(
        sample_data, '月份', ['出院人数', '出院总费用', '出院总材料费'],
        title="示例趋势图"
    )
    
    print("可视化模块初始化完成")
    print(f"示例图表创建成功: {type(trend_fig)}")
