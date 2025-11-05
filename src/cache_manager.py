#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据缓存管理器

主要功能：
1. 自动保存和加载处理后的数据
2. 管理缓存文件和元数据
3. 支持增量上传和删除
4. 缓存状态查询
"""

import os
import json
import pandas as pd
from datetime import datetime
from pathlib import Path
import shutil
import logging

logger = logging.getLogger(__name__)


class CacheManager:
    """数据缓存管理器"""
    
    def __init__(self, cache_dir='data_cache'):
        """
        初始化缓存管理器
        
        Args:
            cache_dir: 缓存目录路径
        """
        self.cache_dir = Path(cache_dir)
        self.processed_dir = self.cache_dir / 'processed'
        self.uploaded_dir = self.cache_dir / 'uploaded'
        self.cache_info_file = self.cache_dir / 'cache_info.json'
        
        # 创建必要的目录
        self._init_directories()
        
        logger.info(f"缓存管理器初始化完成，缓存目录: {self.cache_dir}")
    
    def _init_directories(self):
        """初始化目录结构"""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.uploaded_dir.mkdir(parents=True, exist_ok=True)
        
        # 如果cache_info.json不存在，创建空文件
        if not self.cache_info_file.exists():
            self._save_cache_info({})
    
    def save_data(self, month: str, df: pd.DataFrame, original_file_path: str = None) -> bool:
        """
        保存处理后的数据到缓存
        
        Args:
            month: 月份标识（如'2025-05'）
            df: 处理后的DataFrame
            original_file_path: 原始文件路径（可选）
            
        Returns:
            是否保存成功
        """
        try:
            # 清除DataFrame的attrs（可能包含不可序列化的对象）
            df_copy = df.copy()
            df_copy.attrs = {}
            
            # 保存处理后的数据（Parquet格式，压缩）
            processed_file = self.processed_dir / f'{month}.parquet'
            df_copy.to_parquet(processed_file, compression='gzip', index=False)
            
            file_size = int(processed_file.stat().st_size)  # 转换为int
            
            # 如果提供了原始文件，保存副本
            original_file_name = None
            if original_file_path and os.path.exists(original_file_path):
                original_file_name = os.path.basename(original_file_path)
                uploaded_file = self.uploaded_dir / original_file_name
                shutil.copy2(original_file_path, uploaded_file)
            
            # 更新元数据
            self._update_cache_info(
                month, 
                original_file_name or f'{month}.xlsx',
                len(df),
                file_size,
                str(processed_file)
            )
            
            logger.info(f"数据已缓存: {month}, {len(df)}条记录, {file_size/1024:.1f}KB")
            return True
            
        except Exception as e:
            logger.error(f"保存缓存失败: {month}, 错误: {e}")
            return False
    
    def load_data(self, month: str) -> pd.DataFrame:
        """
        加载指定月份的数据
        
        Args:
            month: 月份标识
            
        Returns:
            DataFrame或None
        """
        try:
            processed_file = self.processed_dir / f'{month}.parquet'
            if processed_file.exists():
                df = pd.read_parquet(processed_file)
                logger.info(f"从缓存加载数据: {month}, {len(df)}条记录")
                return df
            else:
                logger.warning(f"缓存文件不存在: {month}")
                return None
        except Exception as e:
            logger.error(f"加载缓存失败: {month}, 错误: {e}")
            return None
    
    def load_all_data(self) -> dict:
        """
        加载所有缓存的数据
        
        Returns:
            字典 {月份: DataFrame}
        """
        processed_data = {}
        
        try:
            parquet_files = list(self.processed_dir.glob('*.parquet'))
            
            if not parquet_files:
                logger.info("没有找到缓存数据")
                return processed_data
            
            for file in parquet_files:
                month = file.stem
                df = pd.read_parquet(file)
                processed_data[month] = df
                logger.info(f"加载缓存: {month}, {len(df)}条记录")
            
            logger.info(f"成功加载 {len(processed_data)} 个月份的缓存数据")
            
        except Exception as e:
            logger.error(f"加载所有缓存失败: {e}")
        
        return processed_data
    
    def get_cache_info(self) -> dict:
        """
        获取缓存元数据信息
        
        Returns:
            缓存信息字典
        """
        try:
            if self.cache_info_file.exists():
                with open(self.cache_info_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.error(f"读取缓存信息失败: {e}")
        
        return {}
    
    def _save_cache_info(self, cache_info: dict):
        """保存缓存元数据"""
        try:
            # 转换数值类型为Python原生类型
            cache_info_copy = {}
            for month, info in cache_info.items():
                cache_info_copy[month] = {
                    'file_name': str(info['file_name']),
                    'upload_time': str(info['upload_time']),
                    'record_count': int(info['record_count']),
                    'file_size': int(info['file_size']),
                    'processed_file': str(info['processed_file'])
                }
            
            with open(self.cache_info_file, 'w', encoding='utf-8') as f:
                json.dump(cache_info_copy, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存缓存信息失败: {e}")
    
    def _update_cache_info(self, month: str, file_name: str, record_count: int, 
                          file_size: int, processed_file: str):
        """更新缓存元数据"""
        cache_info = self.get_cache_info()
        
        cache_info[month] = {
            'file_name': str(file_name),
            'upload_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'record_count': int(record_count),
            'file_size': int(file_size),
            'processed_file': str(processed_file)
        }
        
        self._save_cache_info(cache_info)
    
    def has_cache(self, month: str) -> bool:
        """
        检查指定月份是否有缓存
        
        Args:
            month: 月份标识
            
        Returns:
            是否存在缓存
        """
        processed_file = self.processed_dir / f'{month}.parquet'
        return processed_file.exists()
    
    def delete_cache(self, month: str) -> bool:
        """
        删除指定月份的缓存
        
        Args:
            month: 月份标识
            
        Returns:
            是否删除成功
        """
        try:
            # 删除处理后的数据
            processed_file = self.processed_dir / f'{month}.parquet'
            if processed_file.exists():
                processed_file.unlink()
                logger.info(f"删除缓存文件: {processed_file}")
            
            # 更新元数据
            cache_info = self.get_cache_info()
            if month in cache_info:
                # 尝试删除原始文件
                original_file = self.uploaded_dir / cache_info[month]['file_name']
                if original_file.exists():
                    original_file.unlink()
                    logger.info(f"删除原始文件: {original_file}")
                
                del cache_info[month]
                self._save_cache_info(cache_info)
            
            logger.info(f"成功删除缓存: {month}")
            return True
            
        except Exception as e:
            logger.error(f"删除缓存失败: {month}, 错误: {e}")
            return False
    
    def clear_all_cache(self) -> bool:
        """
        清空所有缓存
        
        Returns:
            是否清空成功
        """
        try:
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)
                logger.info("已删除整个缓存目录")
            
            # 重新创建目录结构
            self._init_directories()
            
            logger.info("成功清空所有缓存")
            return True
            
        except Exception as e:
            logger.error(f"清空缓存失败: {e}")
            return False
    
    def get_cache_statistics(self) -> dict:
        """
        获取缓存统计信息
        
        Returns:
            统计信息字典
        """
        cache_info = self.get_cache_info()
        
        if not cache_info:
            return {
                'total_months': 0,
                'total_records': 0,
                'total_size': 0,
                'months': []
            }
        
        total_records = sum(info['record_count'] for info in cache_info.values())
        total_size = sum(info['file_size'] for info in cache_info.values())
        months = sorted(cache_info.keys())
        
        return {
            'total_months': len(cache_info),
            'total_records': total_records,
            'total_size': total_size,
            'total_size_mb': total_size / 1024 / 1024,
            'months': months,
            'details': cache_info
        }
    
    def refresh_cache_info(self):
        """刷新缓存元数据（重新扫描文件）"""
        try:
            new_cache_info = {}
            
            for file in self.processed_dir.glob('*.parquet'):
                month = file.stem
                file_size = file.stat().st_size
                
                # 尝试读取记录数
                try:
                    df = pd.read_parquet(file)
                    record_count = len(df)
                except:
                    record_count = 0
                
                new_cache_info[month] = {
                    'file_name': f'{month}.xlsx',
                    'upload_time': datetime.fromtimestamp(file.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S'),
                    'record_count': record_count,
                    'file_size': file_size,
                    'processed_file': str(file)
                }
            
            self._save_cache_info(new_cache_info)
            logger.info(f"缓存信息已刷新，共 {len(new_cache_info)} 个月份")
            
        except Exception as e:
            logger.error(f"刷新缓存信息失败: {e}")


# 使用示例
if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(level=logging.INFO)
    
    # 创建缓存管理器
    cache_mgr = CacheManager()
    
    # 获取统计信息
    stats = cache_mgr.get_cache_statistics()
    print(f"缓存统计: {stats}")

