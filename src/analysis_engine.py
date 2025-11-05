#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
医院手术耗材统计分析引擎

主要功能：
1. 时间序列分析（环比、同比）
2. 异常检测
3. 趋势分析
4. 对比分析
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime, timedelta
import logging
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TimeSeriesAnalyzer:
    """时间序列分析器"""
    
    def __init__(self):
        self.data_history = {}
    
    def add_monthly_data(self, month: str, data: pd.DataFrame):
        """添加月度数据"""
        self.data_history[month] = data
        logger.info(f"添加月度数据: {month}, 记录数: {len(data)}")
    
    def calculate_month_over_month(self, current_month: str, previous_month: str, 
                                  metrics: List[str]) -> pd.DataFrame:
        """
        计算环比增长率
        
        Args:
            current_month: 当前月份
            previous_month: 上个月份
            metrics: 要计算的指标列表
            
        Returns:
            环比分析结果
        """
        if current_month not in self.data_history or previous_month not in self.data_history:
            logger.error("缺少必要的月度数据")
            return pd.DataFrame()
        
        current_data = self.data_history[current_month]
        previous_data = self.data_history[previous_month]
        
        # 按诊断手术组合聚合数据
        current_agg = self._aggregate_by_diagnosis_surgery(current_data, metrics)
        previous_agg = self._aggregate_by_diagnosis_surgery(previous_data, metrics)
        
        # 计算环比
        mom_result = self._calculate_growth_rate(current_agg, previous_agg, metrics, 'MoM')
        
        return mom_result
    
    def calculate_year_over_year(self, current_month: str, same_month_last_year: str,
                                metrics: List[str]) -> pd.DataFrame:
        """
        计算同比增长率
        
        Args:
            current_month: 当前月份
            same_month_last_year: 去年同期月份
            metrics: 要计算的指标列表
            
        Returns:
            同比分析结果
        """
        if current_month not in self.data_history or same_month_last_year not in self.data_history:
            logger.error("缺少必要的年度对比数据")
            return pd.DataFrame()
        
        current_data = self.data_history[current_month]
        last_year_data = self.data_history[same_month_last_year]
        
        # 按诊断手术组合聚合数据
        current_agg = self._aggregate_by_diagnosis_surgery(current_data, metrics)
        last_year_agg = self._aggregate_by_diagnosis_surgery(last_year_data, metrics)
        
        # 计算同比
        yoy_result = self._calculate_growth_rate(current_agg, last_year_agg, metrics, 'YoY')
        
        return yoy_result
    
    def _aggregate_by_diagnosis_surgery(self, data: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
        """按诊断手术组合聚合数据"""
        if '诊断手术组合' not in data.columns:
            # 如果没有组合字段，创建一个
            data = data.copy()
            data['诊断手术组合'] = (data['出院主要诊断描述'].fillna('') + '_' + 
                                data['出院主要手术描述'].fillna(''))
        
        # 聚合函数映射
        agg_funcs = {}
        for metric in metrics:
            if metric in data.columns:
                if '人数' in metric or '总费用' in metric or '总材料费' in metric:
                    agg_funcs[metric] = 'sum'
                elif '占比%' in metric or '次均' in metric or '人均' in metric:
                    agg_funcs[metric] = 'mean'
                else:
                    agg_funcs[metric] = 'sum'
        
        # 添加基础信息
        agg_funcs.update({
            '科室': lambda x: list(x.unique()),
            '出院人数': 'sum'
        })
        
        result = data.groupby('诊断手术组合').agg(agg_funcs).reset_index()
        
        return result
    
    def _calculate_growth_rate(self, current: pd.DataFrame, previous: pd.DataFrame,
                              metrics: List[str], analysis_type: str) -> pd.DataFrame:
        """计算增长率"""
        # 合并数据
        merged = pd.merge(current, previous, on='诊断手术组合', 
                         how='outer', suffixes=('_current', '_previous'))
        
        result_data = []
        
        for _, row in merged.iterrows():
            row_result = {
                '诊断手术组合': row['诊断手术组合'],
                '分析类型': analysis_type
            }
            
            # 计算各指标的增长率
            for metric in metrics:
                current_col = f'{metric}_current'
                previous_col = f'{metric}_previous'
                
                if current_col in merged.columns and previous_col in merged.columns:
                    current_val = row[current_col]
                    previous_val = row[previous_col]
                    
                    if pd.notna(current_val) and pd.notna(previous_val) and previous_val != 0:
                        growth_rate = ((current_val - previous_val) / previous_val) * 100
                        row_result[f'{metric}_增长率%'] = round(growth_rate, 2)
                        row_result[f'{metric}_当前值'] = current_val
                        row_result[f'{metric}_对比值'] = previous_val
                    else:
                        row_result[f'{metric}_增长率%'] = np.nan
                        row_result[f'{metric}_当前值'] = current_val
                        row_result[f'{metric}_对比值'] = previous_val
            
            result_data.append(row_result)
        
        return pd.DataFrame(result_data)
    
    def get_trend_analysis(self, metrics: List[str], months: Optional[List[str]] = None) -> pd.DataFrame:
        """
        获取趋势分析
        
        Args:
            metrics: 要分析的指标
            months: 要分析的月份列表，如果为None则使用所有月份
            
        Returns:
            趋势分析结果
        """
        if months is None:
            months = sorted(self.data_history.keys())
        
        trend_data = []
        
        for month in months:
            if month in self.data_history:
                data = self.data_history[month]
                
                # 计算月度汇总指标
                monthly_summary = {}
                monthly_summary['月份'] = month
                
                for metric in metrics:
                    if metric in data.columns:
                        if '人数' in metric or '总费用' in metric or '总材料费' in metric:
                            monthly_summary[f'{metric}_总计'] = data[metric].sum()
                        elif '占比%' in metric or '次均' in metric or '人均' in metric:
                            monthly_summary[f'{metric}_平均'] = data[metric].mean()
                
                trend_data.append(monthly_summary)
        
        return pd.DataFrame(trend_data)


class AnomalyDetector:
    """异常检测器"""
    
    def __init__(self):
        self.detection_methods = {
            'statistical': self._statistical_anomaly_detection,
            'isolation_forest': self._isolation_forest_detection,
            'business_rules': self._business_rules_detection
        }
    
    def detect_anomalies(self, data: pd.DataFrame, method: str = 'statistical',
                        metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """
        检测异常值
        
        Args:
            data: 要检测的数据
            method: 检测方法 ('statistical', 'isolation_forest', 'business_rules')
            metrics: 要检测的指标列表
            
        Returns:
            异常检测结果
        """
        if method not in self.detection_methods:
            raise ValueError(f"不支持的检测方法: {method}")
        
        if metrics is None:
            metrics = ['出院人数', '出院总费用', '出院总材料费', '次均材料费用', '材料占比%']
        
        # 过滤存在的指标
        available_metrics = [m for m in metrics if m in data.columns]
        
        if not available_metrics:
            logger.warning("没有找到可用的检测指标")
            return pd.DataFrame()
        
        return self.detection_methods[method](data, available_metrics)
    
    def _statistical_anomaly_detection(self, data: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
        """统计方法异常检测（基于Z-score和IQR）"""
        anomalies = []
        
        for metric in metrics:
            if metric not in data.columns:
                continue
                
            metric_data = data[metric].dropna()
            if len(metric_data) == 0:
                continue
            
            # Z-score方法
            z_scores = np.abs(stats.zscore(metric_data))
            z_anomalies = z_scores > 3
            
            # IQR方法
            Q1 = metric_data.quantile(0.25)
            Q3 = metric_data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            iqr_anomalies = (metric_data < lower_bound) | (metric_data > upper_bound)
            
            # 合并异常结果
            combined_anomalies = z_anomalies | iqr_anomalies
            
            # 记录异常数据
            anomaly_indices = metric_data[combined_anomalies].index
            for idx in anomaly_indices:
                anomaly_info = {
                    '异常指标': metric,
                    '异常值': data.loc[idx, metric],
                    '异常类型': 'statistical',
                    'Z_score': z_scores[metric_data.index.get_loc(idx)] if idx in metric_data.index else np.nan,
                    '诊断手术组合': data.loc[idx, '诊断手术组合'] if '诊断手术组合' in data.columns else '',
                    '科室': data.loc[idx, '科室'] if '科室' in data.columns else '',
                    '出院人数': data.loc[idx, '出院人数'] if '出院人数' in data.columns else np.nan,
                    '数据索引': idx
                }
                anomalies.append(anomaly_info)
        
        return pd.DataFrame(anomalies)
    
    def _isolation_forest_detection(self, data: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
        """基于Isolation Forest的异常检测"""
        # 准备数据
        feature_data = data[metrics].dropna()
        if len(feature_data) < 10:  # 数据太少无法进行机器学习检测
            logger.warning("数据量太少，无法进行Isolation Forest检测")
            return pd.DataFrame()
        
        # 标准化数据
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(feature_data)
        
        # 训练Isolation Forest模型
        iso_forest = IsolationForest(contamination=0.1, random_state=42)
        anomaly_labels = iso_forest.fit_predict(scaled_data)
        
        # 获取异常分数
        anomaly_scores = iso_forest.decision_function(scaled_data)
        
        # 记录异常数据
        anomalies = []
        for i, (idx, label, score) in enumerate(zip(feature_data.index, anomaly_labels, anomaly_scores)):
            if label == -1:  # 异常点
                anomaly_info = {
                    '异常指标': 'multiple_metrics',
                    '异常值': str(feature_data.loc[idx].to_dict()),
                    '异常类型': 'isolation_forest',
                    '异常分数': score,
                    '诊断手术组合': data.loc[idx, '诊断手术组合'] if '诊断手术组合' in data.columns else '',
                    '科室': data.loc[idx, '科室'] if '科室' in data.columns else '',
                    '出院人数': data.loc[idx, '出院人数'] if '出院人数' in data.columns else np.nan,
                    '数据索引': idx
                }
                anomalies.append(anomaly_info)
        
        return pd.DataFrame(anomalies)
    
    def _business_rules_detection(self, data: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
        """基于业务规则的异常检测"""
        anomalies = []
        
        # 规则1: 材料占比异常高（>50%）
        if '材料占比%' in data.columns:
            high_material_ratio = data[data['材料占比%'] > 50]
            for idx, row in high_material_ratio.iterrows():
                anomaly_info = {
                    '异常指标': '材料占比%',
                    '异常值': row['材料占比%'],
                    '异常类型': 'business_rule',
                    '规则描述': '材料占比超过50%',
                    '诊断手术组合': row.get('诊断手术组合', ''),
                    '科室': row.get('科室', ''),
                    '出院人数': row.get('出院人数', np.nan),
                    '数据索引': idx
                }
                anomalies.append(anomaly_info)
        
        # 规则2: 次均材料费用异常高（基于分位数）
        if '次均材料费用' in data.columns:
            material_cost_threshold = data['次均材料费用'].quantile(0.95)
            high_material_cost = data[data['次均材料费用'] > material_cost_threshold]
            for idx, row in high_material_cost.iterrows():
                anomaly_info = {
                    '异常指标': '次均材料费用',
                    '异常值': row['次均材料费用'],
                    '异常类型': 'business_rule',
                    '规则描述': f'次均材料费用超过95分位数({material_cost_threshold:.2f})',
                    '诊断手术组合': row.get('诊断手术组合', ''),
                    '科室': row.get('科室', ''),
                    '出院人数': row.get('出院人数', np.nan),
                    '数据索引': idx
                }
                anomalies.append(anomaly_info)
        
        # 规则3: 出院人数与费用不匹配
        if '出院人数' in data.columns and '出院总费用' in data.columns:
            data_copy = data.copy()
            data_copy = data_copy[(data_copy['出院人数'] > 0) & (data_copy['出院总费用'] > 0)]
            if len(data_copy) > 0:
                data_copy['人均费用'] = data_copy['出院总费用'] / data_copy['出院人数']
                cost_per_person_threshold = data_copy['人均费用'].quantile(0.95)
                high_cost_per_person = data_copy[data_copy['人均费用'] > cost_per_person_threshold]
                
                for idx, row in high_cost_per_person.iterrows():
                    anomaly_info = {
                        '异常指标': '人均费用',
                        '异常值': row['人均费用'],
                        '异常类型': 'business_rule',
                        '规则描述': f'人均费用超过95分位数({cost_per_person_threshold:.2f})',
                        '诊断手术组合': row.get('诊断手术组合', ''),
                        '科室': row.get('科室', ''),
                        '出院人数': row.get('出院人数', np.nan),
                        '数据索引': idx
                    }
                    anomalies.append(anomaly_info)
        
        return pd.DataFrame(anomalies)


class ComparisonAnalyzer:
    """对比分析器"""
    
    def __init__(self):
        pass
    
    def compare_departments(self, data: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
        """
        科室间对比分析
        
        Args:
            data: 数据
            metrics: 对比指标
            
        Returns:
            科室对比结果
        """
        if '科室' not in data.columns:
            logger.error("数据中缺少科室信息")
            return pd.DataFrame()
        
        # 按科室聚合
        dept_comparison = data.groupby('科室').agg({
            metric: ['sum', 'mean', 'count'] if metric in data.columns else ['count']
            for metric in metrics
        }).reset_index()
        
        # 扁平化列名
        new_columns = ['科室']
        for metric in metrics:
            if metric in data.columns:
                new_columns.extend([f'{metric}_总计', f'{metric}_平均', f'{metric}_记录数'])
        
        dept_comparison.columns = new_columns[:len(dept_comparison.columns)]
        
        return dept_comparison
    
    def compare_diagnosis_surgery(self, data: pd.DataFrame, metrics: List[str],
                                 top_n: int = 20) -> pd.DataFrame:
        """
        诊断手术组合对比分析
        
        Args:
            data: 数据
            metrics: 对比指标
            top_n: 返回前N个结果
            
        Returns:
            诊断手术对比结果
        """
        if '诊断手术组合' not in data.columns:
            # 创建组合字段
            data = data.copy()
            data['诊断手术组合'] = (data['出院主要诊断描述'].fillna('') + '_' + 
                                data['出院主要手术描述'].fillna(''))
        
        # 按诊断手术组合聚合
        diagnosis_comparison = data.groupby('诊断手术组合').agg({
            metric: ['sum', 'mean', 'count'] if metric in data.columns else ['count']
            for metric in metrics if metric in data.columns
        }).reset_index()
        
        # 按出院人数排序，取前N个
        if '出院人数' in data.columns:
            diagnosis_comparison = diagnosis_comparison.nlargest(top_n, ('出院人数', 'sum'))
        
        return diagnosis_comparison
    
    def cross_department_analysis(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        跨科室分析（找出在多个科室都出现的诊断手术组合）
        
        Args:
            data: 数据
            
        Returns:
            跨科室分析结果
        """
        if '诊断手术组合' not in data.columns:
            data = data.copy()
            data['诊断手术组合'] = (data['出院主要诊断描述'].fillna('') + '_' + 
                                data['出院主要手术描述'].fillna(''))
        
        # 按诊断手术组合分组，统计涉及的科室
        cross_dept = data.groupby('诊断手术组合').agg({
            '科室': ['nunique', lambda x: list(x.unique())],
            '出院人数': 'sum',
            '出院总费用': 'sum' if '出院总费用' in data.columns else 'count',
            '出院总材料费': 'sum' if '出院总材料费' in data.columns else 'count'
        }).reset_index()
        
        # 扁平化列名
        cross_dept.columns = ['诊断手术组合', '涉及科室数', '科室列表', 
                             '总出院人数', '总费用', '总材料费']
        
        # 只保留涉及多个科室的组合
        cross_dept = cross_dept[cross_dept['涉及科室数'] > 1]
        
        # 按涉及科室数和总出院人数排序
        cross_dept = cross_dept.sort_values(['涉及科室数', '总出院人数'], ascending=[False, False])
        
        return cross_dept


class HospitalAnalysisEngine:
    """医院分析引擎主类"""
    
    def __init__(self):
        self.time_analyzer = TimeSeriesAnalyzer()
        self.anomaly_detector = AnomalyDetector()
        self.comparison_analyzer = ComparisonAnalyzer()
    
    def add_monthly_data(self, month: str, data: pd.DataFrame):
        """添加月度数据"""
        self.time_analyzer.add_monthly_data(month, data)
    
    def comprehensive_analysis(self, data: pd.DataFrame, 
                              analysis_config: Dict) -> Dict[str, pd.DataFrame]:
        """
        综合分析
        
        Args:
            data: 分析数据
            analysis_config: 分析配置
            
        Returns:
            分析结果字典
        """
        results = {}
        
        # 异常检测
        if analysis_config.get('anomaly_detection', True):
            anomalies = self.anomaly_detector.detect_anomalies(
                data, 
                method=analysis_config.get('anomaly_method', 'statistical'),
                metrics=analysis_config.get('metrics')
            )
            results['anomalies'] = anomalies
        
        # 科室对比
        if analysis_config.get('department_comparison', True):
            dept_comparison = self.comparison_analyzer.compare_departments(
                data, 
                analysis_config.get('metrics', ['出院人数', '出院总费用', '出院总材料费'])
            )
            results['department_comparison'] = dept_comparison
        
        # 跨科室分析
        if analysis_config.get('cross_department', True):
            cross_dept = self.comparison_analyzer.cross_department_analysis(data)
            results['cross_department'] = cross_dept
        
        # 诊断手术对比
        if analysis_config.get('diagnosis_surgery_comparison', True):
            diagnosis_comparison = self.comparison_analyzer.compare_diagnosis_surgery(
                data,
                analysis_config.get('metrics', ['出院人数', '出院总费用', '出院总材料费']),
                top_n=analysis_config.get('top_n', 20)
            )
            results['diagnosis_surgery_comparison'] = diagnosis_comparison
        
        return results


# 使用示例
if __name__ == "__main__":
    # 这里可以添加测试代码
    logger.info("分析引擎模块加载完成")
    
    # 创建分析引擎
    engine = HospitalAnalysisEngine()
    
    # 示例：如果有数据的话
    # engine.add_monthly_data('2025-07', sample_data)
    # results = engine.comprehensive_analysis(sample_data, {
    #     'anomaly_detection': True,
    #     'department_comparison': True,
    #     'cross_department': True
    # })
    
    print("分析引擎初始化完成")
