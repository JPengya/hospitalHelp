#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
医院手术耗材统计数据处理模块

主要功能：
1. Excel文件解析
2. 数据清洗和标准化
3. 数据验证
4. 跨科室数据处理
"""

import pandas as pd
import numpy as np
import os
import re
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime
import logging

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExcelParser:
    """Excel文件解析器"""
    
    def __init__(self):
        self.expected_columns = [
            '科室', '医疗组', '出院主要诊断描述', '出院主要手术描述', '出院人数',
            '出院总费用', '科室出院总费用', '出院总材料费', '科室总材料费', '次均材料费用',
            '材料占比%', '出院总药费', '科室总药费', '麻醉科开单费用', '麻醉科开单药费',
            '麻醉科开单材料费', '次均药费', '次均药费(不含麻醉药费)', '药占比%',
            '国家谈判药费', '国家集采药费', '均次药费(不含国家谈判药费)', '药占比%(不含国家谈判药费)'
        ]
    
    def parse_excel_file(self, file_path: str) -> pd.DataFrame:
        """
        解析Excel文件
        
        Args:
            file_path: Excel文件路径
            
        Returns:
            解析后的DataFrame
        """
        try:
            logger.info(f"开始解析文件: {file_path}")
            
            # 读取Excel文件，跳过前3行（标题和说明）
            df = pd.read_excel(file_path, skiprows=3)
            
            # 设置正确的列名
            if len(df.columns) >= len(self.expected_columns):
                df.columns = self.expected_columns[:len(df.columns)]
            
            # 删除全空行
            df = df.dropna(how='all')
            
            # 删除说明行
            df = df[~df['科室'].astype(str).str.contains('数据来源|科室组使用', na=False)]
            
            # 提取文件中的日期信息
            date_info = self._extract_date_from_file(file_path)
            if date_info:
                df['数据月份'] = date_info
            
            logger.info(f"解析完成，数据维度: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"解析文件失败: {str(e)}")
            raise
    
    def _extract_date_from_file(self, file_path: str) -> Optional[str]:
        """从文件名或内容中提取日期信息"""
        try:
            # 从文件名中提取日期
            filename = os.path.basename(file_path)
            date_pattern = r'(\d{4})-(\d{2})'
            match = re.search(date_pattern, filename)
            if match:
                year, month = match.groups()
                return f"{year}-{month}"
            
            # 如果文件名中没有日期，尝试从文件内容中提取
            df_header = pd.read_excel(file_path, nrows=5, header=None)
            for _, row in df_header.iterrows():
                for cell in row:
                    if pd.notna(cell) and isinstance(cell, str):
                        match = re.search(r'(\d{4})-(\d{2})-(\d{2})', cell)
                        if match:
                            year, month, _ = match.groups()
                            return f"{year}-{month}"
            
            return None
        except Exception as e:
            logger.warning(f"提取日期信息失败: {str(e)}")
            return None


class DataCleaner:
    """数据清洗器"""
    
    def __init__(self):
        self.numeric_columns = [
            '出院人数', '出院总费用', '科室出院总费用', '出院总材料费', 
            '科室总材料费', '次均材料费用', '材料占比%', '次均药费', '药占比%'
        ]
        
        # 科室名称标准化映射
        self.department_mapping = {
            '内科': ['内科', '内科病房', '内科门诊'],
            '外科': ['外科', '外科病房', '外科门诊'],
            '妇产科': ['妇产科', '妇科', '产科'],
            '儿科': ['儿科', '小儿科', '儿童科'],
            '急诊科': ['急诊科', '急诊', '急诊医学科'],
            '麻醉科': ['麻醉科', '麻醉医学科'],
            '检验科': ['检验科', '化验科', '实验室'],
            '放射科': ['放射科', '影像科', 'CT室', 'MRI室'],
        }
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        清洗数据
        
        Args:
            df: 原始数据DataFrame
            
        Returns:
            清洗后的DataFrame
        """
        logger.info("开始数据清洗")
        
        df_clean = df.copy()
        
        # 1. 数值列转换和清洗
        df_clean = self._clean_numeric_columns(df_clean)
        
        # 2. 文本列清洗
        df_clean = self._clean_text_columns(df_clean)
        
        # 3. 标准化科室名称
        df_clean = self._standardize_departments(df_clean)
        
        # 4. 处理缺失值
        df_clean = self._handle_missing_values(df_clean)
        
        # 5. 数据验证
        df_clean = self._validate_data(df_clean)
        
        logger.info(f"数据清洗完成，最终数据维度: {df_clean.shape}")
        return df_clean
    
    def _clean_numeric_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗数值列"""
        for col in self.numeric_columns:
            if col in df.columns:
                # 转换为数值类型
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
                # 处理异常值（使用IQR方法）
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # 标记异常值但不删除，用于后续分析
                df[f'{col}_异常标记'] = (df[col] < lower_bound) | (df[col] > upper_bound)
        
        return df
    
    def _clean_text_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗文本列"""
        text_columns = ['科室', '医疗组', '出院主要诊断描述', '出院主要手术描述']
        
        for col in text_columns:
            if col in df.columns:
                # 去除前后空格
                df[col] = df[col].astype(str).str.strip()
                
                # 替换空字符串为NaN
                df[col] = df[col].replace('', np.nan)
                df[col] = df[col].replace('nan', np.nan)
        
        return df
    
    def _standardize_departments(self, df: pd.DataFrame) -> pd.DataFrame:
        """标准化科室名称"""
        if '科室' not in df.columns:
            return df
        
        # 创建反向映射
        reverse_mapping = {}
        for standard_name, variants in self.department_mapping.items():
            for variant in variants:
                reverse_mapping[variant] = standard_name
        
        # 应用映射
        df['科室_标准'] = df['科室'].map(reverse_mapping).fillna(df['科室'])
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """处理缺失值"""
        # 对于关键字段，如果缺失则删除该行
        key_columns = ['出院主要诊断描述', '出院人数']
        for col in key_columns:
            if col in df.columns:
                df = df.dropna(subset=[col])
        
        return df
    
    def _validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """数据验证"""
        # 验证出院人数应该大于0
        if '出院人数' in df.columns:
            df = df[df['出院人数'] > 0]
        
        # 验证占比应该在0-100之间
        percentage_columns = [col for col in df.columns if '占比%' in col]
        for col in percentage_columns:
            if col in df.columns:
                df = df[(df[col] >= 0) & (df[col] <= 100) | df[col].isna()]
        
        return df


class DataNormalizer:
    """数据标准化器"""
    
    def normalize_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        数据标准化
        
        Args:
            df: 清洗后的数据
            
        Returns:
            标准化后的数据
        """
        logger.info("开始数据标准化")
        
        df_norm = df.copy()
        
        # 1. 分析列类型
        df_norm = self._analyze_column_types(df_norm)
        
        # 2. 计算衍生指标
        df_norm = self._calculate_derived_metrics(df_norm)
        
        # 3. 添加分类标签
        df_norm = self._add_category_labels(df_norm)
        
        # 4. 创建唯一标识符
        df_norm = self._create_identifiers(df_norm)
        
        logger.info("数据标准化完成")
        return df_norm
    
    def _analyze_column_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """分析列类型并添加元数据"""
        column_info = {}
        
        for col in df.columns:
            col_info = {
                'type': 'unknown',
                'unique_count': df[col].nunique(),
                'null_count': df[col].isnull().sum(),
                'data_type': str(df[col].dtype)
            }
            
            # 判断列类型
            if df[col].dtype in ['int64', 'float64']:
                col_info['type'] = 'numeric'
                col_info['min'] = df[col].min()
                col_info['max'] = df[col].max()
                col_info['mean'] = df[col].mean()
            elif df[col].dtype == 'object':
                if col_info['unique_count'] < len(df) * 0.5:  # 唯一值少于50%，认为是分类列
                    col_info['type'] = 'categorical'
                    col_info['categories'] = list(df[col].dropna().unique()[:20])  # 最多显示20个类别
                else:
                    col_info['type'] = 'text'
            elif df[col].dtype == 'datetime64[ns]':
                col_info['type'] = 'datetime'
                col_info['min_date'] = df[col].min()
                col_info['max_date'] = df[col].max()
            
            column_info[col] = col_info
        
        # 将列信息存储为DataFrame属性
        df.attrs['column_info'] = column_info
        
        return df
    
    def _calculate_derived_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算衍生指标"""
        # 计算人均费用
        if '出院总费用' in df.columns and '出院人数' in df.columns:
            df['人均总费用'] = df['出院总费用'] / df['出院人数']
        
        # 计算材料费占总费用比例
        if '出院总材料费' in df.columns and '出院总费用' in df.columns:
            df['材料费占总费用比例'] = (df['出院总材料费'] / df['出院总费用'] * 100).round(2)
        
        return df
    
    def _add_category_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加分类标签"""
        # 根据出院人数分类
        if '出院人数' in df.columns:
            df['人数规模'] = pd.cut(df['出院人数'], 
                                  bins=[0, 1, 5, 20, 100, float('inf')],
                                  labels=['单例', '小规模', '中规模', '大规模', '超大规模'])
        
        # 根据材料费占比分类
        if '材料占比%' in df.columns:
            df['材料费水平'] = pd.cut(df['材料占比%'],
                                   bins=[0, 10, 20, 30, 50, 100],
                                   labels=['很低', '低', '中等', '高', '很高'])
        
        return df
    
    def _create_identifiers(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建唯一标识符"""
        # 创建诊断-手术组合标识符
        if '出院主要诊断描述' in df.columns and '出院主要手术描述' in df.columns:
            df['诊断手术组合'] = df['出院主要诊断描述'].fillna('') + '_' + df['出院主要手术描述'].fillna('')
        
        # 创建科室-医疗组标识符
        if '科室' in df.columns and '医疗组' in df.columns:
            df['科室医疗组'] = df['科室'].fillna('') + '_' + df['医疗组'].astype(str)
        
        return df


class HospitalDataProcessor:
    """医院数据处理主类"""
    
    def __init__(self):
        self.parser = ExcelParser()
        self.cleaner = DataCleaner()
        self.normalizer = DataNormalizer()
        self.processed_data = {}
    
    def process_single_file(self, file_path: str) -> pd.DataFrame:
        """
        处理单个Excel文件
        
        Args:
            file_path: Excel文件路径
            
        Returns:
            处理后的DataFrame
        """
        logger.info(f"开始处理文件: {file_path}")
        
        # 1. 解析Excel文件
        df_raw = self.parser.parse_excel_file(file_path)
        
        # 2. 数据清洗
        df_clean = self.cleaner.clean_data(df_raw)
        
        # 3. 数据标准化
        df_normalized = self.normalizer.normalize_data(df_clean)
        
        # 4. 存储处理结果
        if '数据月份' in df_normalized.columns:
            month = df_normalized['数据月份'].iloc[0]
            self.processed_data[month] = df_normalized
        
        logger.info(f"文件处理完成: {file_path}")
        return df_normalized
    
    def process_multiple_files(self, file_paths: List[str]) -> Dict[str, pd.DataFrame]:
        """
        批量处理多个Excel文件
        
        Args:
            file_paths: Excel文件路径列表
            
        Returns:
            按月份组织的数据字典
        """
        logger.info(f"开始批量处理 {len(file_paths)} 个文件")
        
        results = {}
        for file_path in file_paths:
            try:
                df = self.process_single_file(file_path)
                if '数据月份' in df.columns:
                    month = df['数据月份'].iloc[0]
                    results[month] = df
            except Exception as e:
                logger.error(f"处理文件 {file_path} 失败: {str(e)}")
                continue
        
        logger.info(f"批量处理完成，成功处理 {len(results)} 个文件")
        return results
    
    def get_cross_department_analysis(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        获取跨科室分析数据
        
        Args:
            df: 处理后的数据
            
        Returns:
            跨科室分析结果
        """
        if '诊断手术组合' not in df.columns:
            return pd.DataFrame()
        
        # 按诊断手术组合分组，统计涉及的科室数量
        cross_dept = df.groupby('诊断手术组合').agg({
            '科室': ['count', 'nunique', lambda x: list(x.unique())],
            '出院人数': 'sum',
            '出院总费用': 'sum',
            '出院总材料费': 'sum'
        }).reset_index()
        
        # 扁平化列名
        cross_dept.columns = ['诊断手术组合', '总记录数', '涉及科室数', '科室列表', 
                             '总出院人数', '总费用', '总材料费']
        
        # 只保留涉及多个科室的组合
        cross_dept = cross_dept[cross_dept['涉及科室数'] > 1]
        
        # 按涉及科室数排序
        cross_dept = cross_dept.sort_values('涉及科室数', ascending=False)
        
        return cross_dept
    
    def get_data_summary(self) -> Dict:
        """获取数据摘要信息"""
        summary = {
            '处理文件数量': len(self.processed_data),
            '数据月份': list(self.processed_data.keys()),
            '总记录数': sum(len(df) for df in self.processed_data.values()),
        }
        
        if self.processed_data:
            # 获取最新月份的数据统计
            latest_month = max(self.processed_data.keys())
            latest_data = self.processed_data[latest_month]
            
            summary.update({
                '最新月份': latest_month,
                '科室数量': latest_data['科室'].nunique() if '科室' in latest_data.columns else 0,
                '诊断类型数量': latest_data['出院主要诊断描述'].nunique() if '出院主要诊断描述' in latest_data.columns else 0,
                '手术类型数量': latest_data['出院主要手术描述'].nunique() if '出院主要手术描述' in latest_data.columns else 0,
            })
        
        return summary


# 使用示例
if __name__ == "__main__":
    # 创建数据处理器
    processor = HospitalDataProcessor()
    
    # 处理单个文件
    template_file = "/Users/jinpeng.deng/PycharmProjects/PythonProject/HospitalHelp/template_data/MDR-DHCWL-YWK-SY-病案首页出院科室医疗组诊断手术耗占比统计-2025-07.xlsx"
    
    if os.path.exists(template_file):
        df_processed = processor.process_single_file(template_file)
        print("数据处理完成！")
        print(f"处理后数据维度: {df_processed.shape}")
        print(f"数据摘要: {processor.get_data_summary()}")
        
        # 跨科室分析
        cross_dept = processor.get_cross_department_analysis(df_processed)
        if not cross_dept.empty:
            print(f"\n跨科室分析结果（前5项）:")
            print(cross_dept.head())
    else:
        print(f"文件不存在: {template_file}")
