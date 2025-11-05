#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级数据分析器

主要功能：
1. 层级筛选（科室->手术/诊断）
2. 灵活的数据聚合和对比
3. 高级异常值筛选
4. 数据导出功能
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
from datetime import datetime
import io

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ColumnAnalyzer:
    """列分析器"""
    
    def __init__(self):
        pass
    
    def get_column_info(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """获取所有列的详细信息"""
        column_info = {}
        
        for col in df.columns:
            info = self._analyze_single_column(df, col)
            column_info[col] = info
        
        return column_info
    
    def _analyze_single_column(self, df: pd.DataFrame, col: str) -> Dict:
        """分析单个列的信息"""
        series = df[col]
        
        info = {
            'name': col,
            'dtype': str(series.dtype),
            'count': len(series),
            'non_null_count': series.notna().sum(),
            'null_count': series.isna().sum(),
            'null_percentage': (series.isna().sum() / len(series)) * 100,
            'unique_count': series.nunique(),
            'unique_percentage': (series.nunique() / len(series)) * 100
        }
        
        # 根据数据类型添加特定信息
        try:
            # 尝试转换为数值类型来判断是否为数值列
            numeric_series = pd.to_numeric(series, errors='coerce')
            numeric_ratio = numeric_series.notna().sum() / len(series)
            
            if numeric_ratio > 0.8 and pd.api.types.is_numeric_dtype(series):
                # 如果80%以上的数据可以转换为数值，且原始类型是数值类型
                info.update(self._analyze_numeric_column(series))
                info['column_type'] = 'numeric'
            elif pd.api.types.is_datetime64_any_dtype(series):
                info.update(self._analyze_datetime_column(series))
                info['column_type'] = 'datetime'
            else:
                info.update(self._analyze_categorical_column(series))
                # 判断是分类列还是文本列
                if info['unique_count'] < len(series) * 0.5:
                    info['column_type'] = 'categorical'
                else:
                    info['column_type'] = 'text'
        except Exception as e:
            # 如果分析失败，默认为文本列
            info.update(self._analyze_categorical_column(series))
            info['column_type'] = 'text'
        
        return info
    
    def _analyze_numeric_column(self, series: pd.Series) -> Dict:
        """分析数值列"""
        try:
            # 过滤掉非数值数据
            numeric_series = pd.to_numeric(series, errors='coerce').dropna()
            
            if len(numeric_series) == 0:
                return {
                    'min': None,
                    'max': None,
                    'mean': None,
                    'median': None,
                    'std': None,
                    'q25': None,
                    'q75': None,
                    'zero_count': 0,
                    'negative_count': 0,
                    'positive_count': 0
                }
            
            # 确保数据是浮点型
            numeric_series = numeric_series.astype(float)
            
            return {
                'min': float(numeric_series.min()),
                'max': float(numeric_series.max()),
                'mean': float(numeric_series.mean()),
                'median': float(numeric_series.median()),
                'std': float(numeric_series.std()),
                'q25': float(numeric_series.quantile(0.25)),
                'q75': float(numeric_series.quantile(0.75)),
                'zero_count': int((numeric_series == 0).sum()),
                'negative_count': int((numeric_series < 0).sum()),
                'positive_count': int((numeric_series > 0).sum())
            }
        except Exception as e:
            # 如果分析失败，返回空值
            return {
                'min': None,
                'max': None,
                'mean': None,
                'median': None,
                'std': None,
                'q25': None,
                'q75': None,
                'zero_count': 0,
                'negative_count': 0,
                'positive_count': 0
            }
    
    def _analyze_datetime_column(self, series: pd.Series) -> Dict:
        """分析日期时间列"""
        return {
            'min_date': series.min(),
            'max_date': series.max(),
            'date_range_days': (series.max() - series.min()).days if series.notna().any() else 0
        }
    
    def _analyze_categorical_column(self, series: pd.Series) -> Dict:
        """分析分类列"""
        value_counts = series.value_counts()
        
        return {
            'top_values': value_counts.head(10).to_dict(),
            'most_frequent': value_counts.index[0] if len(value_counts) > 0 else None,
            'most_frequent_count': value_counts.iloc[0] if len(value_counts) > 0 else 0,
            'categories': list(value_counts.index[:20])  # 前20个类别
        }
    
    def get_available_metrics(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """获取可用的分析指标"""
        column_info = self.get_column_info(df)
        
        metrics = {
            'numeric': [],
            'categorical': [],
            'datetime': [],
            'text': []
        }
        
        for col, info in column_info.items():
            col_type = info['column_type']
            if col_type in metrics:
                metrics[col_type].append(col)
        
        return metrics


class HierarchicalFilter:
    """层级筛选器"""
    
    def __init__(self):
        pass
    
    def get_hierarchy_data(self, df: pd.DataFrame, 
                          parent_col: str, child_cols: List[str]) -> Dict[str, Dict]:
        """获取层级数据结构"""
        hierarchy = {}
        
        if parent_col not in df.columns:
            return hierarchy
        
        # 获取所有父级类别
        parent_values = df[parent_col].dropna().unique()
        
        for parent in parent_values:
            parent_data = df[df[parent_col] == parent]
            hierarchy[parent] = {}
            
            # 获取每个子级的数据
            for child_col in child_cols:
                if child_col in df.columns:
                    child_values = parent_data[child_col].dropna().unique()
                    hierarchy[parent][child_col] = list(child_values)
        
        return hierarchy
    
    def filter_by_hierarchy(self, df: pd.DataFrame, 
                           filters: Dict[str, Any]) -> pd.DataFrame:
        """根据层级筛选条件过滤数据"""
        filtered_df = df.copy()
        
        for col, values in filters.items():
            if col in df.columns and values:
                if isinstance(values, (list, tuple)):
                    filtered_df = filtered_df[filtered_df[col].isin(values)]
                else:
                    filtered_df = filtered_df[filtered_df[col] == values]
        
        return filtered_df


class FlexibleAggregator:
    """灵活聚合器"""
    
    def __init__(self):
        self.aggregation_functions = {
            'sum': 'sum',
            'mean': 'mean',
            'median': 'median',
            'count': 'count',
            'min': 'min',
            'max': 'max',
            'std': 'std',
            'nunique': 'nunique'
        }
    
    def aggregate_data(self, df: pd.DataFrame, 
                      group_by: List[str],
                      metrics: Dict[str, str],
                      filters: Optional[Dict] = None) -> pd.DataFrame:
        """
        灵活的数据聚合
        
        Args:
            df: 数据
            group_by: 分组列
            metrics: 指标和聚合函数的映射 {'列名': '聚合函数'}
            filters: 筛选条件
            
        Returns:
            聚合后的数据
        """
        # 应用筛选条件
        if filters:
            hierarchical_filter = HierarchicalFilter()
            df = hierarchical_filter.filter_by_hierarchy(df, filters)
        
        # 检查分组列是否存在
        valid_group_by = [col for col in group_by if col in df.columns]
        if not valid_group_by:
            return pd.DataFrame()
        
        # 构建聚合字典
        agg_dict = {}
        for metric, func in metrics.items():
            if metric in df.columns and func in self.aggregation_functions:
                agg_dict[metric] = self.aggregation_functions[func]
        
        if not agg_dict:
            return pd.DataFrame()
        
        # 执行聚合
        try:
            result = df.groupby(valid_group_by).agg(agg_dict).reset_index()
            
            # 重命名列
            new_columns = valid_group_by.copy()
            for metric, func in metrics.items():
                if metric in agg_dict:
                    new_columns.append(f"{metric}_{func}")
            
            if len(new_columns) == len(result.columns):
                result.columns = new_columns
            
            return result
        
        except Exception as e:
            logger.error(f"聚合数据时出错: {str(e)}")
            return pd.DataFrame()


class AdvancedAnomalyFilter:
    """高级异常值筛选器"""
    
    def __init__(self):
        pass
    
    def filter_anomalies(self, df: pd.DataFrame, 
                        conditions: List[Dict]) -> pd.DataFrame:
        """
        根据复杂条件筛选异常值
        
        Args:
            df: 数据
            conditions: 筛选条件列表
                格式: [
                    {
                        'column': '列名',
                        'operator': '操作符',  # '>', '<', '>=', '<=', '==', '!=', 'between'
                        'value': 值,
                        'reference_type': '参考类型',  # 'absolute', 'percentage', 'percentile'
                        'reference_months': [月份列表],  # 用于计算参考值
                        'group_by': [分组列]  # 可选，按组计算参考值
                    }
                ]
                
        Returns:
            筛选后的数据
        """
        if not conditions:
            return df
        
        result_df = df.copy()
        
        for condition in conditions:
            try:
                filtered_df = self._apply_single_condition(result_df, condition)
                result_df = filtered_df
            except Exception as e:
                logger.error(f"应用筛选条件时出错: {str(e)}")
                continue
        
        return result_df
    
    def _apply_single_condition(self, df: pd.DataFrame, condition: Dict) -> pd.DataFrame:
        """应用单个筛选条件"""
        column = condition.get('column')
        operator = condition.get('operator', '>')
        value = condition.get('value')
        reference_type = condition.get('reference_type', 'absolute')
        reference_months = condition.get('reference_months', [])
        group_by = condition.get('group_by', [])
        
        if column not in df.columns:
            return df
        
        # 计算参考值
        if reference_type == 'absolute':
            threshold = value
        else:
            threshold = self._calculate_reference_value(
                df, column, value, reference_type, reference_months, group_by
            )
        
        # 应用筛选条件
        if operator == '>':
            mask = df[column] > threshold
        elif operator == '<':
            mask = df[column] < threshold
        elif operator == '>=':
            mask = df[column] >= threshold
        elif operator == '<=':
            mask = df[column] <= threshold
        elif operator == '==':
            mask = df[column] == threshold
        elif operator == '!=':
            mask = df[column] != threshold
        elif operator == 'between':
            if isinstance(threshold, (list, tuple)) and len(threshold) == 2:
                mask = (df[column] >= threshold[0]) & (df[column] <= threshold[1])
            else:
                mask = pd.Series([True] * len(df))
        else:
            mask = pd.Series([True] * len(df))
        
        return df[mask]
    
    def _calculate_reference_value(self, df: pd.DataFrame, column: str, 
                                 value: float, reference_type: str,
                                 reference_months: List[str], 
                                 group_by: List[str]) -> Union[float, pd.Series]:
        """计算参考值"""
        # 筛选参考月份的数据
        if reference_months and '数据月份' in df.columns:
            ref_data = df[df['数据月份'].isin(reference_months)]
        else:
            ref_data = df
        
        if len(ref_data) == 0:
            return value
        
        # 按组计算参考值
        if group_by and all(col in ref_data.columns for col in group_by):
            if reference_type == 'percentage':
                # 计算每组的平均值，然后乘以百分比
                group_means = ref_data.groupby(group_by)[column].mean()
                return group_means * (value / 100)
            elif reference_type == 'percentile':
                # 计算每组的分位数
                return ref_data.groupby(group_by)[column].quantile(value / 100)
        else:
            # 全局计算参考值
            if reference_type == 'percentage':
                return ref_data[column].mean() * (value / 100)
            elif reference_type == 'percentile':
                return ref_data[column].quantile(value / 100)
        
        return value


class MonthlyComparator:
    """月度比较器"""
    
    def __init__(self):
        pass
    
    def compare_monthly_averages(self, data_dict: Dict[str, pd.DataFrame],
                                metrics: List[str],
                                group_by: Optional[List[str]] = None) -> pd.DataFrame:
        """
        比较每个月的平均数据
        
        Args:
            data_dict: 月份数据字典 {'月份': DataFrame}
            metrics: 要比较的指标
            group_by: 分组列（可选）
            
        Returns:
            月度比较结果
        """
        monthly_data = []
        
        for month, df in data_dict.items():
            if group_by:
                # 按组聚合
                valid_group_by = [col for col in group_by if col in df.columns]
                valid_metrics = [col for col in metrics if col in df.columns]
                
                if valid_group_by and valid_metrics:
                    agg_dict = {metric: 'mean' for metric in valid_metrics}
                    month_data = df.groupby(valid_group_by).agg(agg_dict).reset_index()
                    month_data['月份'] = month
                    monthly_data.append(month_data)
            else:
                # 全局聚合
                month_summary = {'月份': month}
                for metric in metrics:
                    if metric in df.columns:
                        month_summary[f'{metric}_平均'] = df[metric].mean()
                        month_summary[f'{metric}_总计'] = df[metric].sum()
                        month_summary[f'{metric}_中位数'] = df[metric].median()
                
                monthly_data.append(month_summary)
        
        if monthly_data:
            if group_by:
                # 合并所有月份的分组数据
                result = pd.concat(monthly_data, ignore_index=True)
            else:
                # 创建月度汇总DataFrame
                result = pd.DataFrame(monthly_data)
            
            return result
        
        return pd.DataFrame()


class DataExporter:
    """数据导出器"""
    
    def __init__(self):
        pass
    
    def export_to_excel(self, data: Union[pd.DataFrame, Dict[str, pd.DataFrame]], 
                       filename: Optional[str] = None) -> io.BytesIO:
        """
        导出数据到Excel
        
        Args:
            data: 要导出的数据，可以是单个DataFrame或多个DataFrame的字典
            filename: 文件名（可选）
            
        Returns:
            Excel文件的字节流
        """
        output = io.BytesIO()
        
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            if isinstance(data, pd.DataFrame):
                # 单个DataFrame
                sheet_name = filename if filename else 'Data'
                data.to_excel(writer, sheet_name=sheet_name, index=False)
            elif isinstance(data, dict):
                # 多个DataFrame
                for sheet_name, df in data.items():
                    if isinstance(df, pd.DataFrame):
                        # 限制sheet名称长度
                        safe_sheet_name = sheet_name[:31] if len(sheet_name) > 31 else sheet_name
                        df.to_excel(writer, sheet_name=safe_sheet_name, index=False)
        
        output.seek(0)
        return output
    
    def create_analysis_report(self, 
                              original_data: pd.DataFrame,
                              filtered_data: pd.DataFrame,
                              analysis_results: Dict,
                              filters_applied: Dict) -> Dict[str, pd.DataFrame]:
        """
        创建分析报告
        
        Args:
            original_data: 原始数据
            filtered_data: 筛选后的数据
            analysis_results: 分析结果
            filters_applied: 应用的筛选条件
            
        Returns:
            包含多个sheet的数据字典
        """
        report_data = {}
        
        # 筛选结果
        if not filtered_data.empty:
            report_data['筛选结果'] = filtered_data
        
        # 筛选条件摘要
        filter_summary = []
        for key, value in filters_applied.items():
            filter_summary.append({
                '筛选条件': key,
                '筛选值': str(value),
                '数据类型': type(value).__name__
            })
        
        if filter_summary:
            report_data['筛选条件'] = pd.DataFrame(filter_summary)
        
        # 数据摘要
        summary_data = []
        summary_data.append({
            '项目': '原始数据行数',
            '数值': len(original_data)
        })
        summary_data.append({
            '项目': '筛选后数据行数',
            '数值': len(filtered_data)
        })
        summary_data.append({
            '项目': '筛选比例',
            '数值': f"{(len(filtered_data) / len(original_data) * 100):.2f}%" if len(original_data) > 0 else "0%"
        })
        
        report_data['数据摘要'] = pd.DataFrame(summary_data)
        
        # 添加其他分析结果
        for key, value in analysis_results.items():
            if isinstance(value, pd.DataFrame) and not value.empty:
                report_data[key] = value
        
        return report_data


# 使用示例
if __name__ == "__main__":
    logger.info("高级分析器模块加载完成")
    
    # 创建各种分析器
    column_analyzer = ColumnAnalyzer()
    hierarchical_filter = HierarchicalFilter()
    flexible_aggregator = FlexibleAggregator()
    anomaly_filter = AdvancedAnomalyFilter()
    monthly_comparator = MonthlyComparator()
    data_exporter = DataExporter()
    
    print("高级分析器初始化完成")
