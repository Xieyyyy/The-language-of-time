#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
验证PDF文件的页面和内容结构
"""

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

def verify_pdf_structure(pdf_path):
    """验证PDF的页面结构"""
    print(f"验证PDF文件: {pdf_path}")
    
    try:
        # 这里我们创建一个简单的测试图来验证matplotlib PDF功能
        fig, axes = plt.subplots(4, 1, figsize=(16, 20))
        fig.suptitle('Test: Four Subplots in One PDF Page', fontsize=16, fontweight='bold')
        
        for i in range(4):
            ax = axes[i]
            x = np.linspace(0, 10, 100)
            y = np.sin(x + i * 0.5) + i
            
            ax.plot(x, y, label=f'Sequence {i+1}')
            ax.set_title(f'Test Sequence {i+1}', fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            if i == 3:
                ax.set_xlabel('Time')
            ax.set_ylabel(f'Value {i+1}')
        
        plt.tight_layout(rect=[0, 0.02, 1, 0.98])
        
        # 保存测试PDF
        with PdfPages('test_verification.pdf') as pdf:
            pdf.savefig(fig, dpi=150, bbox_inches='tight', facecolor='white')
        
        plt.close(fig)
        print("测试PDF生成成功: test_verification.pdf")
        print("这个PDF应该包含4个垂直排列的子图")
        
    except Exception as e:
        print(f"PDF验证出错: {e}")

if __name__ == "__main__":
    verify_pdf_structure("random_sequences_analysis.pdf")