# Visual Question Answering (VQA) Transformer

A deep learning project that combines computer vision and natural language processing to answer questions about images using a Transformer-based architecture with Vision Transformer (ViT) and cross-attention mechanisms.

## 🎯 Overview

This project implements a Visual Question Answering system that can:
- Accept an image and a natural language question as input
- Process visual features using a pre-trained Vision Transformer (ViT-B/16)
- Process text features using a Transformer encoder
- Combine visual and textual information using cross-attention
- Generate accurate answers with confidence scores

**Example:**
- **Image:** A photo of a dog playing in a park
- **Question:** "What animal is shown?"
- **Answer:** "dog" (95.3% confidence)

**Download trained model from here**
https://drive.google.com/file/d/1ISvBoIIFyeQlfjNr2BFwxCrQv4Bi6hq9/view?usp=sharing

## 🏗️ Architecture

The model consists of three main components:

1. **Vision Encoder**: Pre-trained ViT-B/16 (frozen) with projection layer
2. **Text Encoder**: Transformer-based question encoder with embeddings
3. **Cross-Attention Fusion**: Multi-head attention mechanism to combine visual and textual features

### Model Specifications
- Vision: ViT-B/16 (ImageNet pre-trained, 768D → 512D projection)
- Text: Transformer encoder (300D embeddings → 512D)
- Cross-Attention: 8-head attention with 512D features
- Output: Top-3000 answer vocabulary

## 📁 Project Structure

```
cv project/
├── app.py                      # Gradio web interface
├── inference.py                # Inference wrapper class
├── download_vit.py             # Download pre-trained ViT model
├── test_setup.py               # Environment verification script
├── config.yaml                 # Model and training configuration
├── requirements.txt            # Python dependencies
├── vqa_transformer.pth         # Trained model weights
├── start_frontend.bat          # Quick launcher for Windows
├── FRONTEND_README.md          # Frontend usage guide
├── model_architecture.tex      # LaTeX model documentation
│
├── data/
│   ├── annotations/            # VQA v2.0 annotation files
│   │   ├── v2_mscoco_train2014_annotations.json
│   │   └── v2_mscoco_val2014_annotations.json
│   ├── questions/              # VQA v2.0 question files
│   │   ├── v2_OpenEnded_mscoco_train2014_questions.json
│   │   └── v2_OpenEnded_mscoco_val2014_questions.json
│   ├── images/                 # MS COCO images
│   │   ├── train2014/
│   │   └── val2014/
│   └── processed/              # Processed data and vocabularies
│       ├── train_data.pkl
│       ├── val_data.pkl
│       ├── word2idx.pkl
│       └── ans2idx.pkl
│
└── src/
    ├── model.py                # VQATransformer architecture
    ├── data_loader.py          # Dataset and data loading utilities
    ├── preprocesss.py          # Text preprocessing functions
    ├── train.py                # Training script
    └── evaluate.py             # Evaluation metrics
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended, 8GB+ VRAM)
- Windows/Linux/macOS

### Installation

1. **Clone or download the project**
   ```bash
   cd "cv project"
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**
   ```bash
   python test_setup.py
   ```

### Running the Web Interface

**Option 1: Quick Launch (Windows)**
```bash
start_frontend.bat
```

**Option 2: Direct Launch**
```bash
python app.py
```

The Gradio interface will open at `http://127.0.0.1:7860`

### Using the Interface

1. Upload an image (JPG, PNG, etc.)
2. Type your question about the image
3. Click "Submit" to get answers with confidence scores
4. View top-5 predictions ranked by confidence

**Example Questions:**
- "What color is the object?"
- "How many people are in the image?"
- "What is the person doing?"
- "Is this indoors or outdoors?"
- "What animal is shown?"

## 📊 Dataset

This project uses the **VQA v2.0 dataset** built on MS COCO images:

- **Training set**: ~80k images, ~440k questions
- **Validation set**: ~40k images, ~210k questions
- **Answer vocabulary**: Top 3000 most frequent answers

### Download Dataset

1. **Download VQA v2.0 annotations and questions:**
   - [Training annotations](https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Train_mscoco.zip)
   - [Validation annotations](https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip)
   - [Training questions](https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Train_mscoco.zip)
   - [Validation questions](https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip)

2. **Download MS COCO images:**
   - [Train2014 images](http://images.cocodataset.org/zips/train2014.zip)
   - [Val2014 images](http://images.cocodataset.org/zips/val2014.zip)

3. **Place files in the correct directories** as shown in the project structure above.

## 🔧 Training from Scratch

### 1. Preprocess the Data

```bash
python src/preprocesss.py
```

This will:
- Parse questions and annotations
- Build vocabulary mappings (word2idx, ans2idx)
- Create processed datasets saved to `data/processed/`

### 2. Download Pre-trained ViT

```bash
python download_vit.py
```

### 3. Train the Model

```bash
python src/train.py
```

**Training Configuration** (edit `config.yaml`):
```yaml
model:
  embed_dim: 256
  hidden_dim: 512
  attention_dim: 256
  num_heads: 8
  n_layers: 2

training:
  batch_size: 128
  lr: 0.0005
  epochs: 35
```

**Training Progress:**
- Monitor loss and accuracy in the terminal
- Model checkpoints saved as `vqa_transformer.pth`
- Training takes ~6-8 hours on RTX 3070 (8GB VRAM)

### 4. Evaluate the Model

```bash
python src/evaluate.py
```

## 🔬 Model Performance

Expected performance on VQA v2.0 validation set:

- **Overall Accuracy**: ~62-65%
- **Yes/No Questions**: ~78-82%
- **Number Questions**: ~42-46%
- **Other Questions**: ~55-58%

Performance can be improved with:
- Longer training (50+ epochs)
- Larger batch sizes (if GPU memory allows)
- Data augmentation
- Answer vocabulary expansion
- Ensemble methods

## 💻 Inference API

### Python API

```python
from inference import VQAInference
from PIL import Image

# Initialize model
vqa = VQAInference(
    model_path='vqa_transformer.pth',
    word2idx_path='data/processed/word2idx.pkl',
    ans2idx_path='data/processed/ans2idx.pkl'
)

# Load image
image = Image.open('path/to/image.jpg')

# Ask a question
question = "What color is the car?"
predictions = vqa.predict(image, question, top_k=5)

# Display results
for answer, confidence in predictions:
    print(f"{answer}: {confidence:.2%}")
```

### Command Line

```bash
python inference.py --image path/to/image.jpg --question "What is this?"
```

## 🛠️ Configuration

Edit `config.yaml` to customize:

**Data Settings:**
```yaml
data:
  max_answers: 3000        # Answer vocabulary size
  max_question_len: 20     # Maximum question length
```

**Model Settings:**
```yaml
model:
  embed_dim: 256           # Embedding dimension
  hidden_dim: 512          # Hidden layer dimension
  num_heads: 8             # Attention heads
  n_layers: 2              # Transformer layers
```

**Training Settings:**
```yaml
training:
  batch_size: 128          # Batch size
  lr: 0.0005              # Learning rate
  epochs: 35               # Number of epochs
  optimizer: adamw         # Optimizer type
```

## 📦 Requirements

Main dependencies:
- `torch >= 2.0.0` - PyTorch deep learning framework
- `torchvision >= 0.15.0` - Vision models and transforms
- `gradio >= 3.0.0` - Web interface
- `Pillow >= 9.0.0` - Image processing
- `numpy` - Numerical operations
- `pandas` - Data manipulation
- `pyyaml` - Configuration parsing
- `tqdm` - Progress bars
- `scikit-learn` - Evaluation metrics

See `requirements.txt` for complete list.

## 🐛 Troubleshooting

### CUDA Out of Memory
- Reduce `batch_size` in `config.yaml`
- Use CPU mode (slower): edit inference to use `device='cpu'`

### Model Not Found
- Ensure `vqa_transformer.pth` exists in project root
- Check that preprocessing was completed successfully

### Import Errors
- Reinstall dependencies: `pip install -r requirements.txt --force-reinstall`
- Verify Python version: `python --version` (3.8+ required)

### Slow Inference
- Ensure CUDA is available: `torch.cuda.is_available()`
- Check GPU utilization: `nvidia-smi`

## 📚 References

- **VQA v2.0 Dataset**: [Balanced VQA](https://visualqa.org/)
- **Vision Transformer**: [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- **MS COCO**: [Microsoft COCO Dataset](https://cocodataset.org/)
- **Attention Mechanism**: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

## 📄 License

This project is for educational and research purposes. Please cite the VQA v2.0 dataset and MS COCO dataset if you use this code in your research.

## 🤝 Contributing

Contributions are welcome! Potential improvements:
- Add support for VQA v2.0 test set evaluation
- Implement beam search for answer generation
- Add more sophisticated attention mechanisms
- Create REST API endpoint
- Add model interpretability visualizations
- Support for additional datasets

## 📧 Contact

For questions or issues, please open an issue in the project repository.

## 🎓 Acknowledgments

- VQA v2.0 dataset creators
- PyTorch and torchvision teams
- MS COCO dataset contributors
- Gradio framework developers

---

**Made with ❤️ for Computer Vision and NLP**
