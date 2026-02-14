# Career-Setu AI Pro - Requirements Documentation

## Project Overview
Career-Setu AI Pro is an advanced AI-powered interview preparation and skill assessment platform built with FastAPI. It provides technical interview practice, case study analysis, mock tests, and comprehensive skill assessments.

## System Requirements

### Python Version
- Python 3.8 or higher

### Hardware Requirements
- Minimum 8GB RAM (16GB recommended for AI models)
- GPU support optional but recommended for faster AI model inference
- 5GB free disk space for models and dependencies

## Core Dependencies

### Web Framework
- **fastapi** - Modern web framework for building APIs
- **uvicorn[standard]** - ASGI server for running FastAPI
- **python-multipart** - Required for file upload handling

### AI & Machine Learning
- **torch** - PyTorch for deep learning models
- **transformers** - Hugging Face transformers library
  - BART model for text summarization
  - T5 model for question generation
  - Zero-shot classification
  - DistilGPT-2 for text generation

### Natural Language Processing
- **nltk** - Natural Language Toolkit for text processing
  - Sentence tokenization
  - Text analysis

### Document Processing
- **PyPDF2** - PDF reading and text extraction
- **reportlab** - PDF generation for reports and certificates

### External APIs
- **youtube-transcript-api** - Fetch YouTube video transcripts
- **googletrans==4.0.0rc1** - Translation services

### Built-in Python Libraries
- sqlite3 - Database management
- hashlib - Password hashing
- secrets - Secure token generation
- uuid - Unique identifier generation
- logging - Application logging
- pathlib - File path operations
- datetime - Date and time handling
- tempfile - Temporary file management
- json - JSON data handling
- re - Regular expressions

## Installation

### Step 1: Create Virtual Environment
```bash
python -m venv venv311
```

### Step 2: Activate Virtual Environment
**Windows:**
```bash
venv311\Scripts\activate
```

**Linux/Mac:**
```bash
source venv311/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download NLTK Data
The application automatically downloads required NLTK data on first run, but you can manually download:
```python
import nltk
nltk.download('punkt')
```

## Features & Capabilities

### 1. Technical Interview Preparation
- Data structures and algorithms questions
- System design scenarios
- Database design problems
- Distributed systems concepts
- Multiple difficulty levels (Beginner, Intermediate, Advanced)

### 2. Case Study Analysis
- Business scenario analysis
- Small business, startup, and scale-up cases
- Strategic planning exercises
- Problem-solving frameworks

### 3. Mock Tests
- Full-length practice exams
- Comprehensive feedback
- Performance tracking
- Time-based assessments

### 4. Skill Assessment
- Multi-dimensional skill evaluation
- Progress tracking
- Personalized learning paths
- Performance analytics

### 5. AI-Powered Features
- Automatic text summarization
- Question generation from content
- Zero-shot classification
- Text generation for explanations
- Multi-language support

### 6. YouTube Integration
- Transcript extraction
- Content summarization
- Learning resource recommendations
- Video-based learning paths

### 7. PDF Processing
- Resume/document upload
- Text extraction
- Report generation
- Certificate creation

### 8. User Management
- Authentication system
- User profiles
- Progress tracking
- XP and leveling system

## Database Schema

### Tables
1. **users** - User accounts and profiles
2. **interviews** - Interview session records
3. **skills** - User skill assessments
4. **learning_paths** - Learning progress tracking
5. **transcripts** - Cached video transcripts

## Configuration

### Environment Variables (Optional)
- `FASTAPI_ENV` - Development/Production mode
- `DATABASE_PATH` - Custom database location
- `TEMP_DIR` - Temporary file storage location

### Default Settings
- Max questions per session: 5
- Database: SQLite (career_setu.db)
- Temp directory: System temp + career_setu folder
- CORS: Enabled for all origins

## GPU Support

### CUDA (NVIDIA)
If you have an NVIDIA GPU with CUDA support:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### CPU Only
The application works on CPU but will be slower for AI model inference.

## Running the Application

### Development Mode
```bash
uvicorn career_setu:app --reload
```

### Production Mode
```bash
uvicorn career_setu:app --host 0.0.0.0 --port 8000 --workers 4
```

## API Endpoints

The application provides RESTful API endpoints for:
- User authentication
- Interview sessions
- Skill assessments
- YouTube transcript processing
- PDF document handling
- Report generation

## Security Features

- Password hashing with SHA-256
- Secure session tokens
- CORS middleware
- SQL injection prevention
- Input validation

## Performance Considerations

### Model Loading
- AI models are loaded on startup
- First request may be slower
- GPU acceleration recommended for production

### Caching
- Transcript caching to reduce API calls
- Session management for user data
- Temporary file cleanup

## Troubleshooting

### Common Issues

1. **Import errors**: Ensure all dependencies are installed
2. **Model loading failures**: Check available memory and GPU support
3. **Database errors**: Verify write permissions in application directory
4. **YouTube API errors**: Check internet connection and video availability

## Development Notes

- Built with FastAPI 6.0
- Follows RESTful API design principles
- Modular architecture for easy extension
- Comprehensive logging for debugging

## Future Enhancements

- Additional AI models
- More language support
- Advanced analytics dashboard
- Mobile app integration
- Real-time collaboration features

## Support & Documentation

For issues or questions, refer to:
- FastAPI documentation: https://fastapi.tiangolo.com/
- Transformers documentation: https://huggingface.co/docs/transformers/
- PyTorch documentation: https://pytorch.org/docs/

## License

[Specify your license here]

## Version

Current Version: 6.0 (Premium Beautiful Edition)
