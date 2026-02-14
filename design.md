# Career-Setu AI Pro - Design Documentation

## Table of Contents
1. [System Architecture](#system-architecture)
2. [Design Principles](#design-principles)
3. [Component Design](#component-design)
4. [Data Models](#data-models)
5. [API Design](#api-design)
6. [AI/ML Pipeline](#aiml-pipeline)
7. [Security Design](#security-design)
8. [Performance Optimization](#performance-optimization)
9. [UI/UX Design](#uiux-design)

---

## System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Client Layer                          │
│                    (Web Browser/Mobile)                      │
└──────────────────────┬──────────────────────────────────────┘
                       │ HTTP/HTTPS
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI Application                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   Routes &   │  │  Middleware  │  │   CORS       │     │
│  │  Endpoints   │  │   Layer      │  │   Config     │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼               ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│   AI/ML      │ │   Business   │ │   External   │
│   Services   │ │    Logic     │ │     APIs     │
│              │ │              │ │              │
│ • BART       │ │ • Auth       │ │ • YouTube    │
│ • T5         │ │ • Sessions   │ │ • Translate  │
│ • GPT-2      │ │ • Scoring    │ │              │
│ • Classifier │ │ • Analytics  │ │              │
└──────────────┘ └──────────────┘ └──────────────┘
        │              │               │
        └──────────────┼───────────────┘
                       ▼
        ┌──────────────────────────────┐
        │      Data Layer              │
        │  ┌────────────┐ ┌──────────┐│
        │  │  SQLite    │ │  Cache   ││
        │  │  Database  │ │  Storage ││
        │  └────────────┘ └──────────┘│
        └──────────────────────────────┘
```

### Technology Stack

**Backend Framework:**
- FastAPI (Python 3.8+)
- ASGI Server (Uvicorn)

**AI/ML Stack:**
- PyTorch
- Hugging Face Transformers
- NLTK

**Data Storage:**
- SQLite (Relational Database)
- In-memory caching (Python dictionaries)
- File system (Temporary files)

**External Services:**
- YouTube Transcript API
- Google Translate API

---

## Design Principles

### 1. Modularity
- Separation of concerns between AI, business logic, and data layers
- Independent components that can be tested and maintained separately

### 2. Scalability
- Stateless API design for horizontal scaling
- Caching mechanisms to reduce redundant processing
- Async/await patterns for concurrent operations

### 3. Performance
- Model preloading at startup
- GPU acceleration support
- Transcript caching
- Efficient database queries

### 4. Security
- Password hashing (SHA-256)
- Token-based authentication
- Input validation and sanitization
- CORS configuration

### 5. Maintainability
- Clear code structure
- Comprehensive logging
- Error handling
- Type hints (where applicable)

### 6. User Experience
- Fast response times
- Progressive disclosure of complexity
- Multi-language support
- Personalized learning paths

---

## Component Design

### 1. Authentication System

```python
┌─────────────────────────────────────┐
│     Authentication Module           │
├─────────────────────────────────────┤
│ • hash_password()                   │
│ • verify_password()                 │
│ • generate_auth_token()             │
│ • validate_token()                  │
│ • get_current_user()                │
└─────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│        User Database                │
│  • username (unique)                │
│  • email (unique)                   │
│  • password_hash                    │
│  • avatar_color                     │
│  • level, xp, stats                 │
└─────────────────────────────────────┘
```

**Design Decisions:**
- Cookie-based session management
- Secure token generation using secrets module
- Password hashing with SHA-256
- Avatar color for visual identification

### 2. AI/ML Pipeline

```
Input Text
    │
    ▼
┌─────────────────────┐
│  Text Preprocessing │
│  • Tokenization     │
│  • Cleaning         │
└─────────────────────┘
    │
    ├──────────────────┬──────────────────┬──────────────────┐
    ▼                  ▼                  ▼                  ▼
┌─────────┐    ┌─────────────┐    ┌──────────┐    ┌──────────┐
│  BART   │    │     T5      │    │  Zero-   │    │ DistilGPT│
│Summarize│    │  Question   │    │  Shot    │    │   Text   │
│         │    │  Generator  │    │Classifier│    │Generator │
└─────────┘    └─────────────┘    └──────────┘    └──────────┘
    │                  │                  │                  │
    └──────────────────┴──────────────────┴──────────────────┘
                            │
                            ▼
                    ┌───────────────┐
                    │  AI Response  │
                    │   Formatter   │
                    └───────────────┘
```

**Model Selection Rationale:**
- **BART**: State-of-the-art summarization
- **T5**: Flexible text-to-text generation
- **Zero-shot**: Classification without training
- **DistilGPT-2**: Lightweight text generation

### 3. Task Management System

```
┌──────────────────────────────────────────────────┐
│           ULTIMATE_TASK_LIBRARY                  │
├──────────────────────────────────────────────────┤
│                                                  │
│  ┌────────────────┐  ┌────────────────┐        │
│  │   Technical    │  │  Case Study    │        │
│  │   Interview    │  │   Analysis     │        │
│  └────────────────┘  └────────────────┘        │
│                                                  │
│  ┌────────────────┐  ┌────────────────┐        │
│  │   Mock Test    │  │     Skill      │        │
│  │                │  │   Assessment   │        │
│  └────────────────┘  └────────────────┘        │
│                                                  │
│  Each Task Contains:                            │
│  • Title & Description                          │
│  • Difficulty Levels                            │
│  • Questions Bank                               │
│  • Study Guides (Multi-language)                │
│  • YouTube Resources                            │
│  • Topics & Concepts                            │
│  • Tips & Best Practices                        │
└──────────────────────────────────────────────────┘
```

**Design Pattern:** Configuration-driven content management
- Centralized task definitions
- Easy to extend with new task types
- Multi-language support built-in
- Rich metadata for each task

### 4. Session Management

```
┌─────────────────────────────────────┐
│        Session Store                │
│     (In-Memory Dictionary)          │
├─────────────────────────────────────┤
│  session_id: {                      │
│    user_id: int                     │
│    task_type: str                   │
│    difficulty: str                  │
│    questions: list                  │
│    answers: list                    │
│    start_time: datetime             │
│    video_url: str (optional)        │
│  }                                  │
└─────────────────────────────────────┘
```

**Design Decisions:**
- In-memory storage for active sessions
- Persistent storage in database after completion
- UUID-based session identifiers
- Automatic cleanup of expired sessions

### 5. Caching Strategy

```
┌─────────────────────────────────────┐
│      Transcript Cache               │
├─────────────────────────────────────┤
│  video_id: {                        │
│    content: str                     │
│    timestamp: datetime              │
│    summary: str (optional)          │
│  }                                  │
└─────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│    Database Persistence             │
│  (Long-term transcript storage)     │
└─────────────────────────────────────┘
```

**Cache Invalidation:**
- Time-based expiration
- Manual invalidation option
- Database fallback for cache misses

---

## Data Models

### Entity Relationship Diagram

```
┌─────────────────┐
│     Users       │
├─────────────────┤
│ id (PK)         │
│ username        │
│ email           │
│ password_hash   │
│ avatar_color    │
│ level           │
│ total_xp        │
│ total_interviews│
│ avg_score       │
│ created_at      │
└─────────────────┘
         │
         │ 1:N
         ▼
┌─────────────────┐
│   Interviews    │
├─────────────────┤
│ id (PK)         │
│ user_id (FK)    │
│ video_url       │
│ topic           │
│ task_type       │
│ questions       │
│ answers         │
│ score           │
│ duration        │
│ difficulty      │
│ detailed_feedback│
│ ai_feedback     │
│ created_at      │
└─────────────────┘

┌─────────────────┐
│     Skills      │
├─────────────────┤
│ id (PK)         │
│ user_id (FK)    │
│ skill_name      │
│ category        │
│ proficiency     │
│ assessments     │
│ last_assessed   │
└─────────────────┘

┌─────────────────┐
│ Learning Paths  │
├─────────────────┤
│ id (PK)         │
│ user_id (FK)    │
│ path_name       │
│ progress        │
│ completed_tasks │
│ total_tasks     │
│ created_at      │
└─────────────────┘

┌─────────────────┐
│  Transcripts    │
├─────────────────┤
│ video_id (PK)   │
│ content         │
│ source          │
│ summary         │
│ created_at      │
└─────────────────┘
```

### Data Flow

```
User Registration
    │
    ▼
Create User Record → Generate Auth Token → Set Session Cookie
    │
    ▼
User Dashboard (Profile, Stats, History)
    │
    ▼
Select Task Type → Choose Difficulty → Start Session
    │
    ▼
Generate Questions → User Answers → AI Analysis
    │
    ▼
Calculate Score → Generate Feedback → Update Stats
    │
    ▼
Save to Database → Update XP/Level → Show Results
```

---

## API Design

### RESTful Endpoints Structure

```
/                          GET    - Home page
/register                  POST   - User registration
/login                     POST   - User authentication
/logout                    POST   - User logout
/dashboard                 GET    - User dashboard
/start-interview           POST   - Start new interview session
/submit-answer             POST   - Submit answer for question
/complete-interview        POST   - Finish interview session
/youtube-transcript        POST   - Fetch YouTube transcript
/upload-pdf                POST   - Upload and process PDF
/generate-report           GET    - Generate PDF report
/skill-assessment          POST   - Conduct skill assessment
/learning-path             GET    - Get personalized learning path
```

### Request/Response Design

**Example: Start Interview**

Request:
```json
{
  "task_type": "technical_interview",
  "difficulty": "Intermediate",
  "video_url": "https://youtube.com/watch?v=..."
}
```

Response:
```json
{
  "session_id": "uuid-string",
  "questions": [
    {
      "id": 1,
      "text": "Question text...",
      "type": "technical"
    }
  ],
  "duration": 3600,
  "total_questions": 5
}
```

### Error Handling

```python
Standard Error Response:
{
  "error": "Error type",
  "message": "Human-readable message",
  "details": "Additional context",
  "status_code": 400
}
```

---

## AI/ML Pipeline

### Model Loading Strategy

```python
Startup Phase:
    │
    ├─→ Load BART (Summarization)
    │   └─→ Fallback: None if fails
    │
    ├─→ Load T5 (Question Generation)
    │   └─→ Fallback: None if fails
    │
    ├─→ Load Zero-shot Classifier
    │   └─→ Fallback: None if fails
    │
    └─→ Load DistilGPT-2 (Text Generation)
        └─→ Fallback: None if fails

Runtime:
    │
    └─→ Check if model available before use
        └─→ Graceful degradation if unavailable
```

### Text Processing Pipeline

```
Input Text
    │
    ▼
┌─────────────────────┐
│  Chunk Text         │
│  (Max 1024 tokens)  │
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  Process Chunks     │
│  (Parallel if GPU)  │
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  Aggregate Results  │
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  Post-process       │
│  • Format           │
│  • Validate         │
└─────────────────────┘
```

### Question Generation Algorithm

```python
def generate_questions(content, difficulty, count):
    """
    1. Summarize content (BART)
    2. Extract key concepts (NLTK)
    3. Generate questions (T5)
    4. Filter by difficulty
    5. Rank by relevance
    6. Return top N questions
    """
```

---

## Security Design

### Authentication Flow

```
User Login
    │
    ▼
Validate Credentials
    │
    ├─→ Invalid → Return Error
    │
    └─→ Valid
        │
        ▼
    Generate Token (secrets.token_urlsafe)
        │
        ▼
    Store in AUTH_TOKENS dict
        │
        ▼
    Set HTTP-only Cookie
        │
        ▼
    Return Success
```

### Password Security

```python
Password Storage:
    │
    ▼
User Password
    │
    ▼
SHA-256 Hash
    │
    ▼
Store Hash in Database

Password Verification:
    │
    ▼
Input Password
    │
    ▼
SHA-256 Hash
    │
    ▼
Compare with Stored Hash
```

### Input Validation

- SQL injection prevention (parameterized queries)
- XSS prevention (input sanitization)
- File upload validation (type, size)
- URL validation for YouTube links
- Rate limiting (future enhancement)

---

## Performance Optimization

### 1. Model Optimization

```
Strategy:
• Load models once at startup
• Use GPU if available (CUDA)
• Batch processing for multiple requests
• Model quantization (future)
```

### 2. Database Optimization

```sql
-- Indexes for common queries
CREATE INDEX idx_user_email ON users(email);
CREATE INDEX idx_interview_user ON interviews(user_id);
CREATE INDEX idx_skills_user ON skills(user_id);
```

### 3. Caching Strategy

```
Level 1: In-Memory Cache
  • Active sessions
  • Recent transcripts
  • User tokens

Level 2: Database Cache
  • Historical transcripts
  • User profiles
  • Interview history
```

### 4. Async Operations

```python
# Future enhancement
async def process_multiple_videos(urls):
    tasks = [fetch_transcript(url) for url in urls]
    return await asyncio.gather(*tasks)
```

---

## UI/UX Design

### Design System

**Color Palette:**
```
Primary Colors:
• Technical Interview: #667eea (Purple-Blue)
• Case Study: #764ba2 (Purple)
• Mock Test: #45B7D1 (Cyan)
• Skill Assessment: #F7B731 (Gold)

Semantic Colors:
• Success: #28a745
• Warning: #ffc107
• Error: #dc3545
• Info: #17a2b8
```

**Typography:**
- Primary Font: System fonts for performance
- Monospace: For code snippets
- Icon Font: Font Awesome

### User Journey

```
Landing Page
    │
    ├─→ New User → Register → Onboarding
    │                            │
    └─→ Existing User → Login ───┘
                                 │
                                 ▼
                            Dashboard
                                 │
        ┌────────────────────────┼────────────────────────┐
        ▼                        ▼                        ▼
  Select Task Type        View Progress           Access Resources
        │                        │                        │
        ▼                        ▼                        ▼
  Start Session          Analytics View          YouTube Links
        │                                                 │
        ▼                                                 │
  Answer Questions ←───────────────────────────────────────┘
        │
        ▼
  Submit & Review
        │
        ▼
  View Feedback & Score
        │
        ▼
  Download Report (Optional)
```

### Responsive Design

```
Breakpoints:
• Mobile: < 768px
• Tablet: 768px - 1024px
• Desktop: > 1024px

Adaptive Features:
• Collapsible navigation
• Touch-friendly buttons
• Optimized font sizes
• Flexible layouts
```

---

## Scalability Considerations

### Current Architecture Limitations

1. **In-memory storage**: Sessions and cache lost on restart
2. **Single database**: SQLite not ideal for high concurrency
3. **Synchronous processing**: Blocking operations

### Future Enhancements

```
Phase 1: Immediate Improvements
• Redis for session storage
• PostgreSQL for production database
• Async/await for I/O operations

Phase 2: Horizontal Scaling
• Stateless API design (already done)
• Load balancer
• Multiple API instances

Phase 3: Microservices
• Separate AI service
• Separate auth service
• Message queue (RabbitMQ/Kafka)

Phase 4: Cloud Native
• Kubernetes deployment
• Auto-scaling
• Distributed caching
• CDN for static assets
```

---

## Monitoring & Logging

### Logging Strategy

```python
Levels:
• INFO: Normal operations, model loading
• WARNING: Degraded functionality, model failures
• ERROR: Request failures, exceptions
• DEBUG: Detailed debugging info

Log Format:
[TIMESTAMP] [LEVEL] [MODULE] Message
```

### Metrics to Track

- Request latency
- Model inference time
- Cache hit rate
- Error rates
- User engagement metrics
- Database query performance

---

## Testing Strategy

### Unit Tests
- Individual function testing
- Mock external dependencies
- Test edge cases

### Integration Tests
- API endpoint testing
- Database operations
- AI model integration

### Performance Tests
- Load testing
- Stress testing
- Model inference benchmarks

### Security Tests
- Authentication bypass attempts
- SQL injection tests
- XSS vulnerability tests

---

## Deployment Architecture

### Development
```
Local Machine
  └─→ Python venv
      └─→ Uvicorn (reload mode)
          └─→ SQLite database
```

### Production
```
Cloud Server (AWS/GCP/Azure)
  └─→ Docker Container
      └─→ Uvicorn (multiple workers)
          ├─→ PostgreSQL
          ├─→ Redis
          └─→ S3/Cloud Storage
```

---

## Version History

**v6.0 - Premium Beautiful Edition**
- Advanced AI models integration
- Multi-language support
- Enhanced UI/UX
- Comprehensive task library
- Skill assessment system

---

## Future Roadmap

### Short-term (3-6 months)
- [ ] Real-time collaboration
- [ ] Mobile app (React Native)
- [ ] Advanced analytics dashboard
- [ ] More AI models

### Mid-term (6-12 months)
- [ ] Microservices architecture
- [ ] Video interview practice
- [ ] Peer review system
- [ ] Gamification enhancements

### Long-term (12+ months)
- [ ] Enterprise features
- [ ] White-label solution
- [ ] AI-powered career coaching
- [ ] Integration with job platforms

---

## Contributing Guidelines

When extending this system:
1. Follow existing code structure
2. Add comprehensive logging
3. Include error handling
4. Update documentation
5. Write tests
6. Consider performance impact

---

## Conclusion

Career-Setu AI Pro is designed as a scalable, maintainable, and user-friendly platform for interview preparation and skill assessment. The architecture supports future enhancements while maintaining simplicity and performance in the current implementation.
