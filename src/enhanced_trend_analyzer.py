#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强的趋势分析模块

主要功能：
1. 支持按科室、手术、诊断筛选的趋势分析
2. 自动分离不同量级的指标到多个图表
3. 支持离散点状显示
4. 支持原始数据点和聚合数据点同时展示
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class EnhancedTrendAnalyzer:
    """增强的趋势分析器"""
    
    def __init__(self):
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b',
                      '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    def get_categorical_columns(self, data: pd.DataFrame) -> Dict[str, List[str]]:
        """
        自动识别可用于筛选的分类列（中文列）
        
        Args:
            data: 数据框
            
        Returns:
            分类列字典 {列名: [唯一值列表]}
        """
        categorical_cols = {}
        
        for col in data.columns:
            # 跳过数值列和日期列
            if data[col].dtype in ['int64', 'float64', 'datetime64[ns]']:
                continue
            
            # 检查是否为文本列
            if data[col].dtype == 'object':
                # 先检查是否所有非空值都能转换为数字（排除数值型字符串列）
                non_null_values = data[col].dropna()
                if len(non_null_values) == 0:
                    continue
                
                # 尝试转换为数值，如果大部分都能转换，则认为是数值列
                try:
                    numeric_converted = pd.to_numeric(non_null_values, errors='coerce')
                    numeric_ratio = numeric_converted.notna().sum() / len(non_null_values)
                    if numeric_ratio > 0.8:  # 如果80%以上能转为数值，认为是数值列
                        continue
                except:
                    pass
                
                unique_count = data[col].nunique()
                total_count = len(data)
                
                # 根据唯一值数量动态判断
                # 1. 唯一值很少（2-30）且占比<30%，很可能是分类列
                # 2. 唯一值较多（31-100）但占比<10%，可能是分类列（如手术类型）
                is_potential_categorical = False
                
                if 2 <= unique_count <= 30 and unique_count < total_count * 0.3:
                    is_potential_categorical = True
                elif 31 <= unique_count <= 100 and unique_count < total_count * 0.1:
                    is_potential_categorical = True
                
                if is_potential_categorical:
                    # 检查是否包含有意义的文本（排除纯数字编号）
                    sample_values = data[col].dropna().head(20).tolist()
                    if sample_values:
                        # 检查是否至少有一个值包含中文
                        has_chinese = False
                        for val in sample_values:
                            val_str = str(val)
                            if any('\u4e00' <= c <= '\u9fff' for c in val_str):
                                has_chinese = True
                                break
                        
                        # 只保留包含中文的列，排除纯英文、纯数字的列
                        if has_chinese:
                            categorical_cols[col] = sorted(data[col].dropna().unique().tolist())
        
        # 移除重复列（如"科室"和"科室_标准"内容相同）
        categorical_cols = self._remove_duplicate_columns(data, categorical_cols)
        
        return categorical_cols
    
    def _remove_duplicate_columns(self, data: pd.DataFrame, categorical_cols: Dict[str, List[str]]) -> Dict[str, List[str]]:
        """移除内容相同的重复列"""
        cols_to_remove = set()
        col_list = list(categorical_cols.keys())
        
        for i, col1 in enumerate(col_list):
            if col1 in cols_to_remove:
                continue
            for col2 in col_list[i+1:]:
                if col2 in cols_to_remove:
                    continue
                
                # 比较两列的唯一值是否相同
                values1 = set(data[col1].dropna().unique())
                values2 = set(data[col2].dropna().unique())
                
                if values1 == values2:
                    # 保留名称较短或不含下划线的列
                    if len(col2) > len(col1) or '_' in col2:
                        cols_to_remove.add(col2)
                    else:
                        cols_to_remove.add(col1)
        
        # 移除重复列
        return {k: v for k, v in categorical_cols.items() if k not in cols_to_remove}
    
    def analyze_trends_with_filters(self, 
                                   data_dict: Dict[str, pd.DataFrame],
                                   metrics: List[str],
                                   filters: Optional[Dict] = None,
                                   show_individual_points: bool = True) -> Dict:
        """
        带筛选的趋势分析
        
        Args:
            data_dict: 月份数据字典
            metrics: 要分析的指标
            filters: 筛选条件 {'科室': '外科', '出院主要手术描述': '阑尾切除术'}
            show_individual_points: 是否显示原始数据点
            
        Returns:
            分析结果和图表数据
        """
        # 应用筛选
        filtered_data = {}
        for month, df in data_dict.items():
            filtered_df = df.copy()
            
            if filters:
                for col, value in filters.items():
                    if col in filtered_df.columns:
                        if isinstance(value, list):
                            filtered_df = filtered_df[filtered_df[col].isin(value)]
                        else:
                            filtered_df = filtered_df[filtered_df[col] == value]
            
            if len(filtered_df) > 0:
                filtered_data[month] = filtered_df
        
        if not filtered_data:
            return {'error': '没有符合筛选条件的数据'}
        
        # 计算聚合数据
        aggregated_data = []
        individual_points_data = []
        
        for month in sorted(filtered_data.keys()):
            df = filtered_data[month]
            
            # 聚合统计
            month_stats = {'月份': month}
            for metric in metrics:
                if metric in df.columns:
                    month_stats[f'{metric}_平均'] = df[metric].mean()
                    month_stats[f'{metric}_总计'] = df[metric].sum()
                    month_stats[f'{metric}_中位数'] = df[metric].median()
                    month_stats[f'{metric}_最大'] = df[metric].max()
                    month_stats[f'{metric}_最小'] = df[metric].min()
                    month_stats[f'{metric}_标准差'] = df[metric].std()
            
            aggregated_data.append(month_stats)
            
            # 如果要显示原始数据点
            if show_individual_points:
                for _, row in df.iterrows():
                    point_data = {'月份': month}
                    for metric in metrics:
                        if metric in df.columns:
                            point_data[metric] = row[metric]
                    individual_points_data.append(point_data)
        
        return {
            'aggregated': pd.DataFrame(aggregated_data),
            'individual_points': pd.DataFrame(individual_points_data) if individual_points_data else None,
            'filters_applied': filters,
            'data_count': sum(len(df) for df in filtered_data.values())
        }
    
    def create_multi_scale_trend_charts(self, 
                                       trend_data: pd.DataFrame,
                                       metrics: List[str],
                                       individual_points: Optional[pd.DataFrame] = None,
                                       title_prefix: str = "",
                                       font_size: int = 12) -> List[go.Figure]:
        """
        创建多量级趋势图（每个指标一张图）
        
        Args:
            trend_data: 聚合的趋势数据
            metrics: 指标列表
            individual_points: 原始数据点
            title_prefix: 标题前缀
            
        Returns:
            图表列表
        """
        if trend_data.empty:
            return []
        
        figures = []
        
        # 为每个指标创建单独的图表
        for metric in metrics:
            fig = self._create_single_metric_chart(
                trend_data, 
                metric, 
                individual_points,
                title_prefix,
                font_size
            )
            figures.append(fig)
        
        return figures
    
    def _group_metrics_by_scale(self, data: pd.DataFrame, metrics: List[str]) -> Dict[str, List[str]]:
        """根据量级分组指标"""
        metric_scales = {}
        
        for metric in metrics:
            avg_col = f'{metric}_平均'
            if avg_col in data.columns:
                avg_value = data[avg_col].mean()
                metric_scales[metric] = avg_value
        
        if not metric_scales:
            return {'所有指标': metrics}
        
        # 按量级排序
        sorted_metrics = sorted(metric_scales.items(), key=lambda x: x[1], reverse=True)
        
        # 分组逻辑：如果最大值和最小值相差100倍以上，则分组
        if len(sorted_metrics) <= 1:
            return {'所有指标': metrics}
        
        max_scale = sorted_metrics[0][1]
        min_scale = sorted_metrics[-1][1]
        
        if max_scale / min_scale < 100:
            # 量级差异不大，放在一起
            return {'所有指标': metrics}
        
        # 量级差异大，需要分组
        groups = {}
        current_group = []
        current_max = sorted_metrics[0][1]
        
        for metric, scale in sorted_metrics:
            if scale / current_max > 0.01:  # 在同一量级内（差异小于100倍）
                current_group.append(metric)
            else:
                # 开始新的分组
                if current_group:
                    group_name = self._get_group_name(current_group, current_max)
                    groups[group_name] = current_group
                current_group = [metric]
                current_max = scale
        
        # 添加最后一组
        if current_group:
            group_name = self._get_group_name(current_group, current_max)
            groups[group_name] = current_group
        
        return groups if groups else {'所有指标': metrics}
    
    def _get_group_name(self, metrics: List[str], scale: float) -> str:
        """获取分组名称"""
        if scale >= 10000:
            return f"高量级指标 ({', '.join(metrics[:2])}等)"
        elif scale >= 100:
            return f"中量级指标 ({', '.join(metrics[:2])}等)"
        else:
            return f"低量级指标 ({', '.join(metrics[:2])}等)"
    
    def _create_single_metric_chart(self,
                                   trend_data: pd.DataFrame,
                                   metric: str,
                                   individual_points: Optional[pd.DataFrame] = None,
                                   title_prefix: str = "",
                                   font_size: int = 12) -> go.Figure:
        """创建单个指标的趋势图"""
        fig = go.Figure()
        
        avg_col = f'{metric}_平均'
        std_col = f'{metric}_标准差'
        
        if avg_col not in trend_data.columns:
            return fig
        
        color = self.colors[0]  # 使用第一个颜色
        
        # 添加趋势线
        fig.add_trace(go.Scatter(
            x=trend_data['月份'],
            y=trend_data[avg_col],
            mode='lines+markers',
            name=f'{metric} (平均)',
            line=dict(color=color, width=3),
            marker=dict(size=12, symbol='circle'),
            hovertemplate=f'<b>月份:</b> %{{x}}<br><b>{metric}平均:</b> %{{y:.2f}}<extra></extra>'
        ))
        
        # 添加误差范围（如果有标准差）
        if std_col in trend_data.columns:
            upper = trend_data[avg_col] + trend_data[std_col]
            lower = trend_data[avg_col] - trend_data[std_col]
            
            # 添加上界
            fig.add_trace(go.Scatter(
                x=trend_data['月份'],
                y=upper,
                mode='lines',
                line=dict(width=0),
                showlegend=False,
                hoverinfo='skip'
            ))
            
            # 添加下界和填充
            fig.add_trace(go.Scatter(
                x=trend_data['月份'],
                y=lower,
                mode='lines',
                line=dict(width=0),
                fill='tonexty',
                fillcolor=f'rgba{tuple(list(int(color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4)) + [0.2])}',
                name=f'{metric} (±σ)',
                hoverinfo='skip'
            ))
        
        # 绘制原始数据点（离散点状）
        if individual_points is not None and not individual_points.empty and metric in individual_points.columns:
            fig.add_trace(go.Scatter(
                x=individual_points['月份'],
                y=individual_points[metric],
                mode='markers',
                name=f'{metric} (原始数据)',
                marker=dict(
                    color=color,
                    size=5,
                    opacity=0.3,
                    symbol='circle'
                ),
                hovertemplate=f'<b>月份:</b> %{{x}}<br><b>{metric}:</b> %{{y:.2f}}<extra></extra>',
                showlegend=True
            ))
        
        # 根据基础字体大小计算各元素大小
        title_size = int(font_size * 1.5)  # 标题: 基础的1.5倍
        axis_title_size = int(font_size * 1.17)  # 轴标题: 基础的1.17倍
        tick_size = font_size  # 刻度: 基础大小
        legend_size = int(font_size * 0.92)  # 图例: 基础的0.92倍
        text_size = int(font_size * 0.83)  # 数值标注: 基础的0.83倍
        
        # 更新布局，纵坐标使用指标名称
        fig.update_layout(
            title=dict(text=f"{title_prefix}{metric} - 趋势分析", font=dict(size=title_size)),
            xaxis=dict(
                title=dict(text="月份", font=dict(size=axis_title_size)),
                tickfont=dict(size=tick_size),
                type='category',  # 设置为分类轴，只显示数据点
                tickmode='array',  # 使用数组模式
                tickvals=trend_data['月份'].tolist(),  # 只显示实际数据点
                ticktext=trend_data['月份'].tolist()  # 使用月份作为标签
            ),
            yaxis=dict(
                title=dict(
                    text=metric,  # 使用具体的指标名称
                    font=dict(size=axis_title_size),
                    standoff=15
                ),
                tickangle=0,  # 纵坐标刻度水平显示
                tickfont=dict(size=tick_size)
            ),
            font=dict(family='Arial Unicode MS', size=font_size),
            hovermode='closest',
            legend=dict(
                orientation="v",
                yanchor="top",
                y=1,
                xanchor="left",
                x=1.02,
                font=dict(size=legend_size)
            ),
            height=500
        )
        
        # 在趋势线的数据点上添加数值标注
        for trace in fig.data:
            if trace.name and '平均' in trace.name:
                trace.update(
                    textposition='top center',
                    texttemplate='%{y:.1f}',
                    textfont=dict(size=text_size),
                    mode='lines+markers+text'
                )
        
        return fig
    
    def _create_single_trend_chart(self,
                                  trend_data: pd.DataFrame,
                                  metrics: List[str],
                                  individual_points: Optional[pd.DataFrame] = None,
                                  title: str = "趋势分析") -> go.Figure:
        """创建单个趋势图"""
        fig = go.Figure()
        
        # 绘制聚合的趋势线
        for i, metric in enumerate(metrics):
            avg_col = f'{metric}_平均'
            if avg_col in trend_data.columns:
                color = self.colors[i % len(self.colors)]
                
                # 添加趋势线
                fig.add_trace(go.Scatter(
                    x=trend_data['月份'],
                    y=trend_data[avg_col],
                    mode='lines+markers',
                    name=f'{metric} (平均)',
                    line=dict(color=color, width=3),
                    marker=dict(size=10, symbol='circle'),
                    hovertemplate=f'<b>月份:</b> %{{x}}<br><b>{metric}平均:</b> %{{y:.2f}}<extra></extra>'
                ))
                
                # 添加误差范围（如果有标准差）
                std_col = f'{metric}_标准差'
                if std_col in trend_data.columns:
                    upper = trend_data[avg_col] + trend_data[std_col]
                    lower = trend_data[avg_col] - trend_data[std_col]
                    
                    # 添加上界
                    fig.add_trace(go.Scatter(
                        x=trend_data['月份'],
                        y=upper,
                        mode='lines',
                        line=dict(width=0),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
                    
                    # 添加下界和填充
                    fig.add_trace(go.Scatter(
                        x=trend_data['月份'],
                        y=lower,
                        mode='lines',
                        line=dict(width=0),
                        fill='tonexty',
                        fillcolor=f'rgba{tuple(list(int(color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4)) + [0.2])}',
                        name=f'{metric} (±σ)',
                        hoverinfo='skip'
                    ))
        
        # 绘制原始数据点（离散点状）
        if individual_points is not None and not individual_points.empty:
            for i, metric in enumerate(metrics):
                if metric in individual_points.columns:
                    color = self.colors[i % len(self.colors)]
                    
                    fig.add_trace(go.Scatter(
                        x=individual_points['月份'],
                        y=individual_points[metric],
                        mode='markers',
                        name=f'{metric} (原始数据)',
                        marker=dict(
                            color=color,
                            size=4,
                            opacity=0.3,
                            symbol='circle'
                        ),
                        hovertemplate=f'<b>月份:</b> %{{x}}<br><b>{metric}:</b> %{{y:.2f}}<extra></extra>',
                        showlegend=True
                    ))
        
        fig.update_layout(
            title=dict(text=title, font=dict(size=16)),
            xaxis_title="月份",
            yaxis_title="数值",
            font=dict(family='Arial Unicode MS'),
            hovermode='closest',
            legend=dict(
                orientation="v",
                yanchor="top",
                y=1,
                xanchor="left",
                x=1.02
            ),
            height=500
        )
        
        return fig
    
    def create_department_surgery_trend(self,
                                       data_dict: Dict[str, pd.DataFrame],
                                       department: str,
                                       surgery: Optional[str] = None,
                                       metrics: List[str] = None) -> Dict:
        """
        创建特定科室和手术的趋势分析
        
        Args:
            data_dict: 月份数据字典
            department: 科室名称
            surgery: 手术名称（可选）
            metrics: 分析指标
            
        Returns:
            趋势分析结果
        """
        if metrics is None:
            metrics = ['出院总费用', '出院总材料费', '次均材料费用']
        
        filters = {'科室': department}
        if surgery:
            filters['出院主要手术描述'] = surgery
        
        # 获取趋势数据
        result = self.analyze_trends_with_filters(
            data_dict, 
            metrics, 
            filters,
            show_individual_points=True
        )
        
        if 'error' in result:
            return result
        
        # 创建图表
        charts = self.create_multi_scale_trend_charts(
            result['aggregated'],
            metrics,
            result['individual_points'],
            title_prefix=f"{department} - {surgery if surgery else '全部手术'} - "
        )
        
        result['charts'] = charts
        return result


class MetricScaleAnalyzer:
    """指标量级分析器"""
    
    def __init__(self):
        pass
    
    def analyze_metric_scales(self, data: pd.DataFrame, metrics: List[str]) -> Dict:
        """分析指标的量级"""
        scale_info = {}
        
        for metric in metrics:
            if metric in data.columns:
                values = data[metric].dropna()
                if len(values) > 0:
                    scale_info[metric] = {
                        'mean': values.mean(),
                        'median': values.median(),
                        'std': values.std(),
                        'min': values.min(),
                        'max': values.max(),
                        'magnitude': np.log10(values.mean()) if values.mean() > 0 else 0
                    }
        
        return scale_info
    
    def suggest_metric_grouping(self, scale_info: Dict) -> Dict[str, List[str]]:
        """建议指标分组"""
        if not scale_info:
            return {}
        
        # 按量级排序
        sorted_metrics = sorted(scale_info.items(), 
                              key=lambda x: x[1]['magnitude'], 
                              reverse=True)
        
        groups = {}
        current_group = []
        current_magnitude = None
        
        for metric, info in sorted_metrics:
            magnitude = info['magnitude']
            
            if current_magnitude is None:
                current_magnitude = magnitude
                current_group = [metric]
            elif abs(magnitude - current_magnitude) < 2:  # 量级差异小于100倍
                current_group.append(metric)
            else:
                # 保存当前组，开始新组
                group_name = self._get_magnitude_group_name(current_magnitude)
                groups[group_name] = current_group
                
                current_group = [metric]
                current_magnitude = magnitude
        
        # 添加最后一组
        if current_group:
            group_name = self._get_magnitude_group_name(current_magnitude)
            groups[group_name] = current_group
        
        return groups
    
    def _get_magnitude_group_name(self, magnitude: float) -> str:
        """根据量级获取分组名称"""
        if magnitude >= 5:
            return "大额费用类指标 (万元级)"
        elif magnitude >= 3:
            return "中等费用类指标 (千元级)"
        elif magnitude >= 1:
            return "小额费用类指标 (百元级)"
        else:
            return "占比类指标 (%)"


# 使用示例
if __name__ == "__main__":
    logger.info("增强趋势分析模块加载完成")
    
    analyzer = EnhancedTrendAnalyzer()
    scale_analyzer = MetricScaleAnalyzer()
    
    print("增强趋势分析器初始化完成")
