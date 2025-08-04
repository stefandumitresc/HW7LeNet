# LeNet-5 CNN for Scene Recognition

A PyTorch implementation of the classic LeNet-5 Convolutional Neural Network architecture for scene recognition on the MiniPlaces dataset, achieving robust classification performance across 100 scene categories.

## Project Overview

This project implements LeNet-5, one of the pioneering CNN architectures, from scratch using PyTorch. The model was trained and evaluated on the MiniPlaces dataset for scene recognition, with comprehensive hyperparameter analysis to optimize performance.

**Key Achievements:**
- Built complete LeNet-5 architecture with 6 sequential layers
- Achieved competitive accuracy on 100-class scene recognition task
- Analyzed impact of different training configurations on model performance
- Implemented efficient parameter counting and model profiling

## Architecture Implementation

### LeNet-5 Network Structure
The implemented CNN follows the classic LeNet-5 architecture:

```
Input (32×32×3) → Conv1(6@5×5) → ReLU → MaxPool(2×2) → 
Conv2(16@5×5) → ReLU → MaxPool(2×2) → Flatten → 
FC1(256) → ReLU → FC2(128) → ReLU → FC3(100)
```

**Layer Details:**
- **Convolutional Layers:** Feature extraction with 5×5 kernels
- **Activation Functions:** ReLU for non-linearity
- **Pooling:** 2×2 max pooling for dimensionality reduction  
- **Fully Connected:** 256 → 128 → 100 neurons for classification

## Dataset & Performance

**MiniPlaces Dataset:**
- 120,000 images across 100 scene categories
- 32×32 RGB images (kitchen, bedroom, office, etc.)
- Train: 100K | Validation: 10K | Test: 10K split

**Model Statistics:**
- Total trainable parameters: ~62K parameters
- Compact architecture suitable for efficient training
- Multi-class classification with softmax output

## Experimental Analysis

Conducted comprehensive hyperparameter analysis across 7 different training configurations:

| Configuration | Parameter | Value | Purpose |
|--------------|-----------|-------|---------|
| Baseline | Default | - | Reference performance |
| Batch Size | batch_size | 8, 16 | Memory vs convergence trade-off |
| Learning Rate | lr | 0.01, 0.05 | Optimization speed analysis |
| Training Duration | epochs | 5, 20 | Training time vs accuracy |

**Key Findings:**
- Batch size significantly impacts convergence stability
- Learning rate requires careful tuning for optimal performance
- Longer training generally improves validation accuracy
- Model demonstrates good generalization across scene categories

## Technical Implementation

**Core Components:**
- **Custom CNN Class:** Object-oriented PyTorch implementation
- **Forward Pass:** Efficient tensor operations with shape tracking
- **Parameter Counting:** Automated trainable parameter calculation
- **Training Pipeline:** Adam optimizer with cross-entropy loss

**Code Highlights:**
```python
class LeNet(nn.Module):
    def __init__(self, input_shape=(32, 32), num_classes=100):
        # Architecture definition
        
    def forward(self, x):
        # Forward pass with intermediate shape tracking
        return output, shape_dict
```

## Technologies Used

- **Framework:** PyTorch, TorchVision
- **Environment:** Python 3, NumPy
- **Infrastructure:** University computing cluster (CSL)
- **Tools:** tmux for session management, conda for environment

##  Results & Insights

The project successfully demonstrates:
- **Deep Learning Fundamentals:** CNN architecture design and implementation
- **Hyperparameter Optimization:** Systematic analysis of training configurations  
- **Model Analysis:** Parameter counting and computational efficiency
- **Practical Skills:** Large-scale training on computing clusters

**Performance Metrics:**
- Validation accuracy across multiple configurations
- Training time and computational efficiency analysis
- Model size and parameter utilization

## Academic Context

Completed as part of CS540 (Introduction to Artificial Intelligence) coursework, demonstrating proficiency in:
- Neural network architecture design
- PyTorch framework utilization
- Experimental methodology and analysis
- Scientific computing best practices

---

*This implementation showcases practical deep learning skills including CNN design, hyperparameter tuning, and systematic experimentation - key competencies for machine learning engineering roles.*