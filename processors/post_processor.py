import numpy as np
from utils.config import CHARS, PROVINCES

class PostProcessor:
    def decode_plate(self, logits):
        """解码模型输出为车牌号"""
        # 获取每个位置最可能的字符
        preds = np.argmax(logits, axis=-1)
        
        # 转换为字符列表
        char_list = [CHARS[p] for p in preds]
        
        # 去除重复字符（CTC风格）
        plate_str = ""
        last_char = None
        for char in char_list:
            if char != last_char and char != '-':
                plate_str += char
            last_char = char
        
        # 语言模型校正
        if plate_str:
            plate_str = self.apply_language_rules(plate_str)
        
        return plate_str
    
    def apply_language_rules(self, plate_str):
        """应用车牌规则校正"""
        # 1. 省份代码校验
        if plate_str[0] not in PROVINCES:
            # 找最相似的省份字符
            min_dist = float('inf')
            best_province = plate_str[0]
            for p in PROVINCES:
                dist = self.edit_distance(p, plate_str[0])
                if dist < min_dist:
                    min_dist = dist
                    best_province = p
            plate_str = best_province + plate_str[1:]
        
        # 2. 长度校验（普通车牌7位，新能源8位）
        if len(plate_str) < 7:
            # 尝试补全
            plate_str = self.complete_plate(plate_str)
        elif len(plate_str) > 8:
            # 移除多余字符
            plate_str = plate_str[:8]
        
        # 3. 特殊车牌处理（警车、使馆车等）
        if len(plate_str) > 1 and plate_str[1] in ['警', '学', '使', '领', '港', '澳']:
            # 确保特殊车牌格式正确
            if len(plate_str) < 8:
                plate_str = plate_str[:2] + plate_str[2:].upper()
        
        return plate_str
    
    def edit_distance(self, s1, s2):
        """计算编辑距离"""
        if len(s1) < len(s2):
            return self.edit_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def complete_plate(self, plate_str):
        """尝试补全不完整的车牌"""
        # 简单规则：普通车牌7位，新能源8位
        if len(plate_str) == 6 and plate_str[0] in PROVINCES:
            # 可能是漏掉了最后一位
            return plate_str + "X"  # X表示未知
        return plate_str
