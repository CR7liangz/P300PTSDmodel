import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
import numpy as np

def create_architecture_diagram():
    """Create a visual diagram of the improved PTSD P300 classification model"""
    
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Colors
    colors = {
        'input': '#E8F4FD',
        'cnn': '#B3E5FC', 
        'transformer': '#81C784',
        'attention': '#FFB74D',
        'classifier': '#F48FB1',
        'output': '#CE93D8',
        'multitask': '#FFCC80'
    }
    
    # Title
    ax.text(8, 9.5, 'Improved CNN+Transformer Model for PTSD P300 Classification', 
            fontsize=16, fontweight='bold', ha='center')
    
    # Input EEG data
    input_box = FancyBboxPatch((0.5, 7), 2, 1.5, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['input'], 
                               edgecolor='black', linewidth=1.5)
    ax.add_patch(input_box)
    ax.text(1.5, 7.75, 'EEG Input\n(64 channels\n×512 timepoints)', 
            ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Multi-scale CNN
    cnn_boxes = []
    cnn_labels = ['Temporal Conv\n(25×1)', 'Temporal Conv\n(13×1)', 'Temporal Conv\n(7×1)']
    for i, label in enumerate(cnn_labels):
        box = FancyBboxPatch((3.5, 6.5 + i*0.8), 1.8, 0.7, 
                             boxstyle="round,pad=0.05", 
                             facecolor=colors['cnn'], 
                             edgecolor='black', linewidth=1)
        ax.add_patch(box)
        ax.text(4.4, 6.85 + i*0.8, label, ha='center', va='center', fontsize=9)
    
    # Concatenation
    concat_box = FancyBboxPatch((6, 7.3), 1.5, 0.8, 
                                boxstyle="round,pad=0.05", 
                                facecolor=colors['cnn'], 
                                edgecolor='black', linewidth=1.5)
    ax.add_patch(concat_box)
    ax.text(6.75, 7.7, 'Concat &\nSpatial Conv', ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Positional Encoding
    pos_enc_box = FancyBboxPatch((8.5, 7.5), 1.8, 0.6, 
                                 boxstyle="round,pad=0.05", 
                                 facecolor=colors['transformer'], 
                                 edgecolor='black', linewidth=1)
    ax.add_patch(pos_enc_box)
    ax.text(9.4, 7.8, 'Positional\nEncoding', ha='center', va='center', fontsize=9)
    
    # Transformer Encoder Layers
    transformer_y_positions = [5.8, 5.0, 4.2]
    for i, y_pos in enumerate(transformer_y_positions):
        transformer_box = FancyBboxPatch((8.5, y_pos), 2.5, 0.6, 
                                         boxstyle="round,pad=0.05", 
                                         facecolor=colors['transformer'], 
                                         edgecolor='black', linewidth=1.5)
        ax.add_patch(transformer_box)
        ax.text(9.75, y_pos + 0.3, f'Transformer Layer {i+1}\n(Multi-Head Attention + FFN)', 
                ha='center', va='center', fontsize=9)
    
    # CLS Token
    cls_box = Circle((7.5, 5.5), 0.3, facecolor=colors['attention'], edgecolor='black', linewidth=1.5)
    ax.add_patch(cls_box)
    ax.text(7.5, 5.5, 'CLS', ha='center', va='center', fontsize=8, fontweight='bold')
    
    # Attention Fusion
    attention_box = FancyBboxPatch((11.5, 5), 2, 0.8, 
                                   boxstyle="round,pad=0.05", 
                                   facecolor=colors['attention'], 
                                   edgecolor='black', linewidth=1.5)
    ax.add_patch(attention_box)
    ax.text(12.5, 5.4, 'Attention\nFusion', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Classification Head
    classifier_box = FancyBboxPatch((11.5, 3), 2, 1.2, 
                                    boxstyle="round,pad=0.05", 
                                    facecolor=colors['classifier'], 
                                    edgecolor='black', linewidth=1.5)
    ax.add_patch(classifier_box)
    ax.text(12.5, 3.6, 'Classification\nHead\n(3-layer MLP)', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Main Output
    output_box = FancyBboxPatch((14, 3.2), 1.5, 0.8, 
                                boxstyle="round,pad=0.05", 
                                facecolor=colors['output'], 
                                edgecolor='black', linewidth=1.5)
    ax.add_patch(output_box)
    ax.text(14.75, 3.6, 'PTSD/HC\nClassification', ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Multi-task outputs
    multitask_boxes = [
        (14, 1.8, 'P300\nAmplitude'),
        (14, 0.8, 'P300\nLatency')
    ]
    
    for x, y, label in multitask_boxes:
        box = FancyBboxPatch((x, y), 1.5, 0.6, 
                             boxstyle="round,pad=0.05", 
                             facecolor=colors['multitask'], 
                             edgecolor='black', linewidth=1)
        ax.add_patch(box)
        ax.text(x + 0.75, y + 0.3, label, ha='center', va='center', fontsize=9)
    
    # Arrows
    arrow_props = dict(arrowstyle='->', lw=2, color='black')
    
    # Input to CNN
    ax.annotate('', xy=(3.5, 7.75), xytext=(2.5, 7.75), arrowprops=arrow_props)
    
    # CNN to Concat
    for i in range(3):
        ax.annotate('', xy=(6, 7.7), xytext=(5.3, 6.85 + i*0.8), arrowprops=arrow_props)
    
    # Concat to Pos Encoding
    ax.annotate('', xy=(8.5, 7.8), xytext=(7.5, 7.7), arrowprops=arrow_props)
    
    # Through Transformer layers
    ax.annotate('', xy=(8.5, 5.8), xytext=(9.4, 7.5), arrowprops=arrow_props)
    ax.annotate('', xy=(9.75, 5.0), xytext=(9.75, 5.8), arrowprops=arrow_props)
    ax.annotate('', xy=(9.75, 4.2), xytext=(9.75, 5.0), arrowprops=arrow_props)
    
    # To Attention Fusion
    ax.annotate('', xy=(11.5, 5.4), xytext=(11, 5.4), arrowprops=arrow_props)
    
    # From CLS token
    ax.annotate('', xy=(11.5, 5.2), xytext=(7.8, 5.5), arrowprops=arrow_props)
    
    # To outputs
    ax.annotate('', xy=(11.5, 3.6), xytext=(12.5, 5.0), arrowprops=arrow_props)
    ax.annotate('', xy=(14, 3.6), xytext=(13.5, 3.6), arrowprops=arrow_props)
    
    # To multi-task outputs
    ax.annotate('', xy=(14, 2.1), xytext=(12.5, 3.0), arrowprops=arrow_props)
    ax.annotate('', xy=(14, 1.1), xytext=(12.5, 3.0), arrowprops=arrow_props)
    
    # Add improvement annotations
    improvements = [
        (2, 1, "Key Improvements:\n• Multi-scale temporal feature extraction\n• Enhanced transformer with CLS token\n• Attention-based feature fusion\n• Multi-task learning capability\n• Advanced regularization techniques"),
        (8, 1, "Regularization:\n• Dropout layers\n• Batch normalization\n• Layer normalization\n• Residual connections")
    ]
    
    for x, y, text in improvements:
        box = FancyBboxPatch((x-0.2, y-0.2), 4.4, 1.4, 
                             boxstyle="round,pad=0.1", 
                             facecolor='#F5F5F5', 
                             edgecolor='gray', linewidth=1, alpha=0.8)
        ax.add_patch(box)
        ax.text(x, y, text, fontsize=9, va='bottom', ha='left')
    
    plt.tight_layout()
    plt.savefig('/workspace/improved_model_architecture.png', dpi=300, bbox_inches='tight')
    plt.savefig('/workspace/improved_model_architecture.pdf', bbox_inches='tight')
    plt.show()


def create_comparison_diagram():
    """Create a comparison between original and improved model"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Original model (left)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis('off')
    ax1.set_title('Original CNN+Transformer Model', fontsize=14, fontweight='bold', pad=20)
    
    # Simple CNN
    original_cnn = FancyBboxPatch((1, 7), 3, 1, boxstyle="round,pad=0.1", 
                                  facecolor='#B3E5FC', edgecolor='black', linewidth=1.5)
    ax1.add_patch(original_cnn)
    ax1.text(2.5, 7.5, 'Basic CNN', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Simple Transformer
    original_transformer = FancyBboxPatch((5, 7), 3, 1, boxstyle="round,pad=0.1", 
                                          facecolor='#81C784', edgecolor='black', linewidth=1.5)
    ax1.add_patch(original_transformer)
    ax1.text(6.5, 7.5, 'Basic Transformer', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Simple Classifier
    original_classifier = FancyBboxPatch((3, 4), 3, 1, boxstyle="round,pad=0.1", 
                                         facecolor='#F48FB1', edgecolor='black', linewidth=1.5)
    ax1.add_patch(original_classifier)
    ax1.text(4.5, 4.5, 'Basic MLP', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Output
    original_output = FancyBboxPatch((3.5, 1), 2, 1, boxstyle="round,pad=0.1", 
                                     facecolor='#CE93D8', edgecolor='black', linewidth=1.5)
    ax1.add_patch(original_output)
    ax1.text(4.5, 1.5, 'Binary Output', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Arrows for original
    arrow_props = dict(arrowstyle='->', lw=2, color='black')
    ax1.annotate('', xy=(5, 7.5), xytext=(4, 7.5), arrowprops=arrow_props)
    ax1.annotate('', xy=(4.5, 5), xytext=(6.5, 7), arrowprops=arrow_props)
    ax1.annotate('', xy=(4.5, 2), xytext=(4.5, 4), arrowprops=arrow_props)
    
    # Improved model (right)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis('off')
    ax2.set_title('Improved CNN+Transformer Model', fontsize=14, fontweight='bold', pad=20)
    
    # Multi-scale CNN
    improved_cnn = FancyBboxPatch((0.5, 7), 4, 1.5, boxstyle="round,pad=0.1", 
                                  facecolor='#B3E5FC', edgecolor='black', linewidth=2)
    ax2.add_patch(improved_cnn)
    ax2.text(2.5, 7.75, 'Multi-scale CNN\n+ Spatial Filtering', ha='center', va='center', 
             fontsize=10, fontweight='bold')
    
    # Enhanced Transformer
    improved_transformer = FancyBboxPatch((5.5, 7), 4, 1.5, boxstyle="round,pad=0.1", 
                                          facecolor='#81C784', edgecolor='black', linewidth=2)
    ax2.add_patch(improved_transformer)
    ax2.text(7.5, 7.75, 'Enhanced Transformer\n+ CLS Token + Pos Encoding', 
             ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Attention Fusion
    attention_fusion = FancyBboxPatch((2, 5), 3, 1, boxstyle="round,pad=0.1", 
                                      facecolor='#FFB74D', edgecolor='black', linewidth=2)
    ax2.add_patch(attention_fusion)
    ax2.text(3.5, 5.5, 'Attention Fusion', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Advanced Classifier
    improved_classifier = FancyBboxPatch((6, 5), 3, 1, boxstyle="round,pad=0.1", 
                                         facecolor='#F48FB1', edgecolor='black', linewidth=2)
    ax2.add_patch(improved_classifier)
    ax2.text(7.5, 5.5, 'Deep MLP\n+ Regularization', ha='center', va='center', 
             fontsize=10, fontweight='bold')
    
    # Multi-task outputs
    main_output = FancyBboxPatch((2, 2.5), 2.5, 0.8, boxstyle="round,pad=0.1", 
                                 facecolor='#CE93D8', edgecolor='black', linewidth=2)
    ax2.add_patch(main_output)
    ax2.text(3.25, 2.9, 'PTSD Classification', ha='center', va='center', fontsize=10, fontweight='bold')
    
    amplitude_output = FancyBboxPatch((5.5, 2.5), 2, 0.8, boxstyle="round,pad=0.1", 
                                      facecolor='#FFCC80', edgecolor='black', linewidth=1.5)
    ax2.add_patch(amplitude_output)
    ax2.text(6.5, 2.9, 'P300 Amplitude', ha='center', va='center', fontsize=10, fontweight='bold')
    
    latency_output = FancyBboxPatch((8, 2.5), 2, 0.8, boxstyle="round,pad=0.1", 
                                    facecolor='#FFCC80', edgecolor='black', linewidth=1.5)
    ax2.add_patch(latency_output)
    ax2.text(9, 2.9, 'P300 Latency', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Arrows for improved
    ax2.annotate('', xy=(5.5, 7.75), xytext=(4.5, 7.75), arrowprops=arrow_props)
    ax2.annotate('', xy=(3.5, 6), xytext=(2.5, 7), arrowprops=arrow_props)
    ax2.annotate('', xy=(7.5, 6), xytext=(7.5, 7), arrowprops=arrow_props)
    ax2.annotate('', xy=(3.25, 3.3), xytext=(5, 5), arrowprops=arrow_props)
    ax2.annotate('', xy=(6.5, 3.3), xytext=(7, 5), arrowprops=arrow_props)
    ax2.annotate('', xy=(9, 3.3), xytext=(7.5, 5), arrowprops=arrow_props)
    
    plt.tight_layout()
    plt.savefig('/workspace/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig('/workspace/model_comparison.pdf', bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    print("Creating improved model architecture diagram...")
    create_architecture_diagram()
    
    print("Creating model comparison diagram...")  
    create_comparison_diagram()
    
    print("Diagrams saved as PNG and PDF files.")