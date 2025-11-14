import torch
import pickle
from PIL import Image
from torchvision import transforms
from src.model import VQATransformer
from src.preprocesss import normalize_text

class VQAInference:
    def __init__(self, model_path, word2idx_path, ans2idx_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load vocabularies
        with open(word2idx_path, 'rb') as f:
            self.word2idx = pickle.load(f)
        with open(ans2idx_path, 'rb') as f:
            self.ans2idx = pickle.load(f)
        
        # Create reverse mapping for answers
        self.idx2ans = {v: k for k, v in self.ans2idx.items()}
        
        # Initialize model
        vocab_size = len(self.word2idx)
        ans_size = len(self.ans2idx)
        
        self.model = VQATransformer(
            vocab_size=vocab_size,
            ans_size=ans_size,
            embed_dim=256,
            hidden_dim=512,
            num_heads=8
        )
        
        # Load trained weights
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"✅ Model loaded successfully on {self.device}")
        print(f"📊 Vocabulary size: {vocab_size}")
        print(f"📊 Answer vocabulary size: {ans_size}")
    
    def preprocess_question(self, question, max_len=20):
        """Convert question text to tensor of word indices."""
        question = normalize_text(question)
        words = question.split()[:max_len]
        indices = [self.word2idx.get(w, self.word2idx['<unk>']) for w in words]
        
        # Pad to max_len
        if len(indices) < max_len:
            indices += [self.word2idx['<pad>']] * (max_len - len(indices))
        
        return torch.tensor(indices, dtype=torch.long)
    
    def preprocess_image(self, image):
        """Convert PIL image to tensor."""
        if image.mode != 'RGB':
            image = image.convert('RGB')
        return self.transform(image)
    
    def predict(self, image, question, top_k=5):
        """
        Predict answer for given image and question.
        
        Args:
            image: PIL Image or path to image
            question: str, question about the image
            top_k: int, number of top answers to return
            
        Returns:
            list of tuples (answer, confidence)
        """
        # Load image if path is provided
        if isinstance(image, str):
            image = Image.open(image)
        
        # Preprocess
        img_tensor = self.preprocess_image(image).unsqueeze(0).to(self.device)
        ques_tensor = self.preprocess_question(question).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(img_tensor, ques_tensor)
            probs = torch.softmax(logits, dim=1)
            top_probs, top_indices = torch.topk(probs, top_k, dim=1)
        
        # Convert to answers
        results = []
        for prob, idx in zip(top_probs[0], top_indices[0]):
            answer = self.idx2ans.get(idx.item(), '<unk>')
            confidence = prob.item()
            results.append((answer, confidence))
        
        return results

if __name__ == "__main__":
    # Example usage
    vqa = VQAInference(
        model_path='vqa_transformer.pth',
        word2idx_path='data/processed/word2idx.pkl',
        ans2idx_path='data/processed/ans2idx.pkl'
    )
    
    # Test with a sample image
    # image_path = "path/to/your/image.jpg"
    # question = "What is in the image?"
    # predictions = vqa.predict(image_path, question)
    # print(f"\nQuestion: {question}")
    # print("Top predictions:")
    # for ans, conf in predictions:
    #     print(f"  {ans}: {conf:.2%}")
