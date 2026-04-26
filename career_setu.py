
from fastapi import FastAPI, Form, UploadFile, File, HTTPException, Cookie
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from youtube_transcript_api import YouTubeTranscriptApi
from nltk.tokenize import sent_tokenize
from PyPDF2 import PdfReader
import nltk
import re
import uuid
import tempfile
import logging
from pathlib import Path
from datetime import datetime, timedelta
import sqlite3
import hashlib
import secrets
import json
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

# ============== TRANSFORMERS & LLM ==============
import torch
from transformers import pipeline

nltk.download("punkt", quiet=True)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info("🚀 Loading Advanced NLP Models...")

try:
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn", device=0 if torch.cuda.is_available() else -1)
    logger.info("✓ BART Summarizer loaded")
except Exception as e:
    summarizer = None
    logger.warning(f"Summarizer: {e}")

try:
    question_generator = pipeline("text2text-generation", model="t5-base", device=0 if torch.cuda.is_available() else -1)
    logger.info("✓ T5 Question Generator loaded")
except Exception as e:
    question_generator = None
    logger.warning(f"Question generator: {e}")

try:
    classifier = pipeline("zero-shot-classification", device=0 if torch.cuda.is_available() else -1)
    logger.info("✓ Zero-shot Classifier loaded")
except Exception as e:
    classifier = None
    logger.warning(f"Classifier: {e}")

try:
    text_generator = pipeline("text-generation", model="distilgpt2", device=0 if torch.cuda.is_available() else -1)
    logger.info("✓ DistilGPT-2 Generator loaded")
except Exception as e:
    text_generator = None
    logger.warning(f"Text generator: {e}")

try:
    from googletrans import Translator
    translator = Translator()
except:
    translator = None

app = FastAPI(title="Career-Setu AI Pro - Premium Beautiful Edition", version="6.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============== CONFIG ==============
MAX_QUESTIONS = 5
TEMP_DIR = Path(tempfile.gettempdir()) / "career_setu"
TEMP_DIR.mkdir(exist_ok=True)
DB_PATH = "career_setu.db"

SESSIONS = {}
TRANSCRIPT_CACHE = {}
CACHE_TIMESTAMPS = {}
AUTH_TOKENS = {}

# Specific task templates
ULTIMATE_TASK_LIBRARY = {
    "technical_interview": {
        "title": "Technical Interview",
        "icon": "fa-laptop-code",
        "description": "Master technical questions with deep explanations and best practices",
        "color": "#667eea",
        "youtube_resources": [
            {
                "title": "Data Structures Complete Guide",
                "channel": "freeCodeCamp",
                "duration": "4 hours",
                "link": "https://www.youtube.com/watch?v=RBSGKlAvoiM"
            },
            {
                "title": "System Design Interview Guide",
                "channel": "TechLead",
                "duration": "6 hours",
                "link": "https://www.youtube.com/watch?v=xpDnVSmNFwY"
            },
            {
                "title": "Algorithms Explained",
                "channel": "Abdul Bari",
                "duration": "5 hours",
                "link": "https://www.youtube.com/watch?v=0IAPZzGSbME"
            },
            {
                "title": "LeetCode Problem Solving",
                "channel": "NeetCode",
                "duration": "Ongoing series",
                "link": "https://www.youtube.com/c/NeetCode"
            }
        ],
        "topics": {
            "Beginner": [
                {
                    "name": "Arrays & Strings",
                    "questions": 8,
                    "concepts": ["Array operations", "String manipulation", "Two pointers", "Sliding window"],
                    "youtube": "https://www.youtube.com/watch?v=37CE9q6D5F0"
                },
                {
                    "name": "Linked Lists",
                    "questions": 8,
                    "concepts": ["Node structure", "Insertion/Deletion", "Reversal", "Cycle detection"],
                    "youtube": "https://www.youtube.com/watch?v=NobHlGUjV3g"
                },
                {
                    "name": "Trees & Graphs",
                    "questions": 8,
                    "concepts": ["Tree traversal", "BST operations", "Graph DFS/BFS", "Path finding"],
                    "youtube": "https://www.youtube.com/watch?v=0IAPZzGSbME"
                },
                {
                    "name": "Sorting & Searching",
                    "questions": 8,
                    "concepts": ["QuickSort", "MergeSort", "Binary Search", "Complexity analysis"],
                    "youtube": "https://www.youtube.com/watch?v=XKnYZXM6MNQ"
                }
            ],
            "Intermediate": [
                {
                    "name": "Dynamic Programming",
                    "questions": 8,
                    "concepts": ["Memoization", "Tabulation", "State definition", "Optimization"],
                    "youtube": "https://www.youtube.com/watch?v=oBt53YbR9Kk"
                },
                {
                    "name": "Hash Tables & Maps",
                    "questions": 8,
                    "concepts": ["Hash function", "Collision handling", "Load factor", "Custom hashing"],
                    "youtube": "https://www.youtube.com/watch?v=shs0KM3wKv8"
                },
                {
                    "name": "Stack & Queue",
                    "questions": 8,
                    "concepts": ["LIFO/FIFO", "Expression evaluation", "BFS with queue", "Monotonic stack"],
                    "youtube": "https://www.youtube.com/watch?v=wjI1WNcIntg"
                },
                {
                    "name": "Heaps & Priority Queues",
                    "questions": 8,
                    "concepts": ["Min/Max heap", "Heap operations", "Priority queue", "Heap sort"],
                    "youtube": "https://www.youtube.com/watch?v=t0Cf8wnyK8s"
                }
            ],
            "Advanced": [
                {
                    "name": "System Design",
                    "questions": 8,
                    "concepts": ["Scalability", "Load balancing", "Caching", "Database sharding"],
                    "youtube": "https://www.youtube.com/watch?v=xpDnVSmNFwY"
                },
                {
                    "name": "Database Design",
                    "questions": 8,
                    "concepts": ["Normalization", "Indexing", "Query optimization", "ACID properties"],
                    "youtube": "https://www.youtube.com/watch?v=4Z9KEBexzcM"
                },
                {
                    "name": "Distributed Systems",
                    "questions": 8,
                    "concepts": ["CAP theorem", "Consistency", "Replication", "Consensus algorithms"],
                    "youtube": "https://www.youtube.com/watch?v=dS0L6GFekzg"
                },
                {
                    "name": "Advanced Algorithms",
                    "questions": 8,
                    "concepts": ["Graph algorithms", "NP-Complete", "Approximation", "Randomized"],
                    "youtube": "https://www.youtube.com/watch?v=sNcSFLxNO5c"
                }
            ]
        },
        "questions": {
            "Beginner": [
                "Explain the difference between arrays and linked lists. When would you use each?",
                "What is the time complexity of binary search and why?",
                "Describe the concept of polymorphism with a real-world example.",
                "What are the ACID properties in databases and why are they important?",
                "Explain the principles of RESTful API design.",
                "What is the difference between SQL and NoSQL databases?",
                "Describe the MVC architecture pattern.",
                "What is Object-Oriented Programming and its main principles?"
            ],
            "Intermediate": [
                "Design a URL shortening service (like bit.ly). Walk through your approach.",
                "Explain microservices architecture and its advantages/disadvantages.",
                "How would you optimize a slow database query? Walk through your debugging process.",
                "Design a real-time notification system for 10 million users.",
                "Explain different cache invalidation strategies and their trade-offs.",
                "How do you handle distributed transactions across multiple databases?",
                "Design a recommendation system for an e-commerce platform.",
                "Explain load balancing strategies and when to use each."
            ],
            "Advanced": [
                "Design a globally distributed database system with eventual consistency.",
                "Explain CAP theorem and how it affects system design decisions.",
                "How would you design a self-healing, fault-tolerant system?",
                "Design a real-time collaborative editing platform (like Google Docs).",
                "Explain advanced caching strategies (LRU, LFU, TTL) and implementation.",
                "How do you handle Byzantine fault tolerance in distributed systems?",
                "Design a machine learning infrastructure for real-time predictions.",
                "Explain advanced security protocols and encryption mechanisms."
            ]
        },
        "study_guides": {
            "en": {
                "title": "Technical Interview Master Guide",
                "sections": [
                    {
                        "title": "1. Fundamentals",
                        "content": """
                        Understanding the basics is crucial:
                        
                        TIME COMPLEXITY:
                        • O(1) - Constant: Direct access, simple operations
                        • O(log n) - Logarithmic: Binary search, balanced trees
                        • O(n) - Linear: Simple loops, array traversal
                        • O(n log n) - Linearithmic: Merge sort, heap sort
                        • O(n²) - Quadratic: Nested loops, bubble sort
                        • O(2^n) - Exponential: Recursive problems
                        • O(n!) - Factorial: Permutations
                        
                        SPACE COMPLEXITY:
                        • Auxiliary space needed for data structures
                        • Stack space for recursion
                        • Heap space for dynamic allocation
                        
                        DATA STRUCTURES:
                        • Arrays: Fast access O(1), slow insertion/deletion O(n)
                        • Linked Lists: Slow access O(n), fast insertion/deletion O(1)
                        • Hash Tables: Average O(1), worst O(n)
                        • Binary Search Trees: Average O(log n), worst O(n)
                        • Heaps: O(log n) operations, useful for priority queues
                        • Graphs: Depends on representation and algorithm
                        """
                    },
                    {
                        "title": "2. Problem-Solving Approach",
                        "content": """
                        STEP 1: UNDERSTAND THE PROBLEM
                        • Read carefully and ask clarifying questions
                        • Identify inputs, outputs, and constraints
                        • Consider edge cases and special scenarios
                        
                        STEP 2: THINK OF EXAMPLES
                        • Work through a few examples by hand
                        • Identify patterns and connections
                        • Test with edge cases (empty, single element, etc.)
                        
                        STEP 3: BRAINSTORM SOLUTIONS
                        • Start with brute force approach
                        • Consider different data structures
                        • Look for optimization opportunities
                        
                        STEP 4: OPTIMIZE
                        • Time complexity: Can we do better?
                        • Space complexity: Can we use less memory?
                        • Trade-offs: What are we trading?
                        
                        STEP 5: IMPLEMENT
                        • Write clean, readable code
                        • Handle edge cases explicitly
                        • Add comments for complex logic
                        
                        STEP 6: TEST
                        • Test with provided examples
                        • Test with edge cases
                        • Verify time/space complexity
                        """
                    },
                    {
                        "title": "3. Common Patterns",
                        "content": """
                        TWO POINTERS:
                        • Moving in same direction for sorted arrays
                        • Moving towards each other for target sum
                        
                        SLIDING WINDOW:
                        • Use for contiguous subarrays
                        • Maintain window size or constraints
                        
                        FAST & SLOW POINTERS:
                        • Cycle detection in linked lists
                        • Finding middle element
                        
                        MERGE INTERVALS:
                        • Sort by start time
                        • Merge overlapping intervals
                        
                        TOPOLOGICAL SORT:
                        • Use for directed acyclic graphs
                        • Course prerequisites problems
                        
                        BINARY SEARCH:
                        • Must work on sorted array/answer space
                        • Can solve search and optimization problems
                        
                        DYNAMIC PROGRAMMING:
                        • Define state clearly
                        • Find base cases and transitions
                        • Optimize with memoization or tabulation
                        """
                    }
                ]
            },
            "hi": {
                "title": "तकनीकी साक्षात्कार मास्टर गाइड",
                "sections": [
                    {
                        "title": "1. बुनियादी बातें",
                        "content": """
                        बुनियाद को समझना बेहद महत्वपूर्ण है:
                        
                        समय जटिलता (TIME COMPLEXITY):
                        • O(1) - स्थिर: सीधी पहुंच, सरल ऑपरेशन
                        • O(log n) - लॉगरिदमिक: बाइनरी सर्च, संतुलित पेड़
                        • O(n) - रैखिक: साधारण लूप, सरणी ट्रैवर्सल
                        • O(n log n) - रैखिक लॉगरिदमिक: मर्ज सॉर्ट, हीप सॉर्ट
                        • O(n²) - द्विघात: नेस्टेड लूप, बबल सॉर्ट
                        • O(2^n) - घातांक: पुनरावर्ती समस्याएं
                        • O(n!) - भाज्य: क्रमचय
                        
                        डेटा संरचनाएं:
                        • सरणी: तेज पहुंच O(1), धीमा सम्मिलन/विलोपन O(n)
                        • लिंक्ड सूची: धीमी पहुंच O(n), तेज सम्मिलन/विलोपन O(1)
                        • हैश तालिका: औसत O(1), सबसे खराब O(n)
                        • बाइनरी सर्च ट्री: औसत O(log n), सबसे खराब O(n)
                        • हीप: O(log n) ऑपरेशन, प्राथमिकता कतार के लिए उपयोगी
                        • ग्राफ: प्रतिनिधित्व और एल्गोरिदम पर निर्भर
                        """
                    }
                ]
            }
        },
        "tips": [
            "Practice coding problems daily for 1-2 hours",
            "Understand time and space complexity for each solution",
            "Learn system design patterns and trade-offs",
            "Review recent technologies and frameworks",
            "Practice mock interviews with timers",
            "Analyze mistakes and learn from solutions",
            "Stay updated with industry trends"
        ]
    },
    
    "case_study": {
        "title": "Case Study Analysis",
        "icon": "fa-book",
        "description": "Analyze real-world business scenarios and develop solutions",
        "color": "#764ba2",
        "youtube_resources": [
            {
                "title": "Business Case Studies Analysis",
                "channel": "Harvard Business School",
                "duration": "Ongoing",
                "link": "https://www.youtube.com/watch?v=w7p2Sctq8Zw"
            },
            {
                "title": "McKinsey Problem Solving",
                "channel": "CaseCoach",
                "duration": "8 hours",
                "link": "https://www.youtube.com/watch?v=P8w7MeKIAGg"
            }
        ],
        "topics": {
            "Small Business": [
                {
                    "name": "Retail Business Expansion",
                    "questions": 8,
                    "focus": "Local expansion, customer retention"
                },
                {
                    "name": "Online Transition",
                    "questions": 8,
                    "focus": "Digital strategy, e-commerce setup"
                },
                {
                    "name": "Cost Reduction",
                    "questions": 8,
                    "focus": "Operational efficiency, margins"
                },
                {
                    "name": "Team Growth",
                    "questions": 8,
                    "focus": "Hiring, culture, structure"
                }
            ],
            "Startup": [
                {
                    "name": "Product-Market Fit",
                    "questions": 8,
                    "focus": "Market validation, customer feedback"
                },
                {
                    "name": "Growth Strategy",
                    "questions": 8,
                    "focus": "User acquisition, retention"
                },
                {
                    "name": "Fundraising",
                    "questions": 8,
                    "focus": "Pitch, valuation, investor relations"
                },
                {
                    "name": "Competitive Position",
                    "questions": 8,
                    "focus": "Differentiation, market positioning"
                }
            ],
            "Scale-up": [
                {
                    "name": "International Expansion",
                    "questions": 8,
                    "focus": "Market selection, localization"
                },
                {
                    "name": "M&A Strategy",
                    "questions": 8,
                    "focus": "Integration, synergies"
                },
                {
                    "name": "Organization Design",
                    "questions": 8,
                    "focus": "Structure, culture, processes"
                },
                {
                    "name": "Product Diversification",
                    "questions": 8,
                    "focus": "New offerings, portfolio management"
                }
            ]
        },
        "questions": {
            "Small Business": [
                "A local restaurant wants to go online. What's your strategy?",
                "How would you help a retail shop increase foot traffic?",
                "A family business wants to scale. What are key steps?",
                "How to improve customer retention for an ecommerce store?",
                "Strategies for a struggling local startup to survive?",
                "How to launch a new product in a competitive market?",
                "How to reduce operational costs without compromising quality?",
                "How to build a loyal customer base from scratch?"
            ],
            "Startup": [
                "Launching a ride-sharing app in a new market. Plan your strategy.",
                "A fintech startup is losing users. How would you fix it?",
                "Design a growth strategy for a B2B SaaS product.",
                "How would you pivot if market demand changes?",
                "What strategies achieve product-market fit?",
                "How to scale your team efficiently?",
                "Fundraising strategy for a B2B startup?",
                "How to compete against well-funded market leaders?"
            ],
            "Scale-up": [
                "Expanding into 3 new international markets. How to prioritize?",
                "Design a supply chain optimization strategy.",
                "How to increase market share against established competitors?",
                "How to maintain startup culture while scaling 10x?",
                "Design a successful M&A integration strategy.",
                "How to diversify revenue streams?",
                "Building a data-driven organization from chaos?",
                "What moats would you build at enterprise scale?"
            ]
        },
        "study_guides": {
            "en": {
                "title": "Case Study Analysis Guide",
                "sections": [
                    {
                        "title": "Framework for Case Analysis",
                        "content": """
                        1. UNDERSTAND THE PROBLEM
                        • What is the company trying to achieve?
                        • What are the main challenges?
                        • What constraints exist?
                        
                        2. GATHER DATA
                        • Financial metrics and trends
                        • Market size and growth rate
                        • Competitive landscape
                        • Customer insights
                        
                        3. ANALYZE
                        • Break down the problem into components
                        • Calculate key metrics (ROI, payback period, etc.)
                        • Identify root causes
                        
                        4. DEVELOP SOLUTIONS
                        • Multiple options with pros/cons
                        • Realistic implementation timeline
                        • Resource requirements
                        
                        5. PRESENT RECOMMENDATIONS
                        • Clear action steps
                        • Expected outcomes
                        • Risk mitigation
                        """
                    }
                ]
            },
            "hi": {
                "title": "केस स्टडी विश्लेषण गाइड",
                "sections": [
                    {
                        "title": "विश्लेषण के लिए ढांचा",
                        "content": "केस स्टडी विश्लेषण के लिए फ्रेमवर्क..."
                    }
                ]
            }
        }
    },
    
    "mock_test": {
        "title": "Mock Test",
        "icon": "fa-graduation-cap",
        "description": "Full-length practice exam with comprehensive feedback",
        "color": "#45B7D1",
        "youtube_resources": [
            {
                "title": "Interview Preparation Masterclass",
                "channel": "Exponent",
                "duration": "10 hours",
                "link": "https://www.youtube.com/watch?v=xKkFWtCHB5U"
            }
        ],
        "questions": {
            "Beginner": [
                "Define the three main pillars of OOP with examples.",
                "Explain inheritance with a real-world example.",
                "What is the difference between compilation and interpretation?",
                "Describe the software development life cycle phases.",
                "What are design patterns and why are they important?",
                "Explain version control and its importance.",
                "What is unit testing and its benefits?",
                "Describe modularity in software design."
            ],
            "Intermediate": [
                "Design and implement a caching layer for a web application.",
                "How would you implement a rate limiter?",
                "Explain and design a pub-sub messaging system.",
                "How to handle concurrent requests safely?",
                "Design a search engine indexing system.",
                "How to implement database sharding?",
                "Design a fault-tolerant system.",
                "How to implement circuit breaker pattern?"
            ],
            "Advanced": [
                "Design a system handling 1 million requests per second.",
                "How would you build a consistent distributed cache?",
                "Design a blockchain-based supply chain system.",
                "How to implement a distributed consensus algorithm?",
                "Design a real-time data analytics platform.",
                "How would you build quantum-resistant encryption?",
                "Design an edge computing network.",
                "How to implement an autonomous self-optimizing system?"
            ]
        }
    },
    
    "skill_assessment": {
        "title": "Skill Assessment",
        "icon": "fa-star",
        "description": "Evaluate your skills across multiple dimensions with detailed metrics",
        "color": "#F7B731",
        "youtube_resources": [
            {
                "title": "Professional Development Path",
                "channel": "LinkedIn Learning",
                "duration": "Ongoing",
                "link": "https://www.youtube.com/user/LinkedInLearning"
            }
        ],
        "dimensions": [
            "Technical Proficiency",
            "Practical Application",
            "Problem-Solving",
            "Communication",
            "Leadership",
            "Creativity",
            "Collaboration",
            "Learning Ability"
        ],
        "questions": {
            "Novice": [
                "What foundational concepts must you understand first?",
                "How would you start learning systematically?",
                "What mistakes do beginners commonly make?",
                "How to build a strong foundation?",
                "What resources are most valuable?",
                "How to practice effectively?",
                "How to measure initial progress?",
                "What mindset is essential?"
            ],
            "Intermediate": [
                "How would you advance to the next level?",
                "What intermediate concepts should you master?",
                "How to apply knowledge in real projects?",
                "How to solve complex problems?",
                "What projects strengthen skills?",
                "How to learn from experienced practitioners?",
                "What specializations interest you?",
                "How to develop professional-level competency?"
            ],
            "Advanced": [
                "How do you become a subject matter expert?",
                "What advanced techniques must you master?",
                "How to contribute to field innovation?",
                "What emerging areas should you focus on?",
                "How to mentor others effectively?",
                "What trends should you monitor?",
                "How to maintain expertise over time?",
                "How to push field boundaries?"
            ]
        }
    }
}

# ============== DATABASE ==============
def init_db():
    """Initialize advanced database schema."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    c.execute('''CREATE TABLE IF NOT EXISTS users
                (id INTEGER PRIMARY KEY, username TEXT UNIQUE, email TEXT UNIQUE, 
                 password_hash TEXT, avatar_color TEXT, level INTEGER DEFAULT 1,
                 total_xp INTEGER DEFAULT 0, total_interviews INTEGER DEFAULT 0,
                 avg_score REAL DEFAULT 0, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS interviews
                (id INTEGER PRIMARY KEY, user_id INTEGER, video_url TEXT, 
                 topic TEXT, task_type TEXT, questions TEXT, answers TEXT,
                 score REAL, duration INTEGER, difficulty TEXT,
                 detailed_feedback TEXT, ai_feedback TEXT,
                 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                 FOREIGN KEY(user_id) REFERENCES users(id))''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS skills
                (id INTEGER PRIMARY KEY, user_id INTEGER, skill_name TEXT, 
                 category TEXT, proficiency REAL, assessments INTEGER,
                 last_assessed TIMESTAMP, FOREIGN KEY(user_id) REFERENCES users(id))''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS learning_paths
                (id INTEGER PRIMARY KEY, user_id INTEGER, path_name TEXT,
                 progress REAL, completed_tasks INTEGER, total_tasks INTEGER,
                 created_at TIMESTAMP, FOREIGN KEY(user_id) REFERENCES users(id))''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS transcripts
                (video_id TEXT PRIMARY KEY, content TEXT, source TEXT, 
                 summary TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    
    conn.commit()
    conn.close()
    logger.info("Database initialized with advanced schema")

init_db()

# ============== AUTHENTICATION ==============
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    pwd_hash = hashlib.pbkdf2_hmac('sha256', password.encode(), salt.encode(), 100000)
    return f"{salt}${pwd_hash.hex()}"

def verify_password(stored_hash: str, password: str) -> bool:
    try:
        salt, pwd_hash = stored_hash.split('$')
        check_hash = hashlib.pbkdf2_hmac('sha256', password.encode(), salt.encode(), 100000)
        return pwd_hash == check_hash.hex()
    except:
        return False

def create_user(username: str, email: str, password: str) -> dict:
    try:
        colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA07A", "#98D8C8", "#F7B731", "#5F27CD"]
        avatar_color = colors[hash(username) % len(colors)]
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        pwd_hash = hash_password(password)
        c.execute('INSERT INTO users (username, email, password_hash, avatar_color) VALUES (?, ?, ?, ?)',
                 (username, email, pwd_hash, avatar_color))
        conn.commit()
        user_id = c.lastrowid
        conn.close()
        return {"id": user_id, "username": username, "email": email, "avatar_color": avatar_color}
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=400, detail="User already exists")

def get_user(username: str, password: str) -> dict:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT id, username, email, password_hash, avatar_color, level, total_xp FROM users WHERE username = ?', (username,))
    user = c.fetchone()
    conn.close()
    
    if not user or not verify_password(user[3], password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    return {"id": user[0], "username": user[1], "email": user[2], "avatar_color": user[4], "level": user[5], "total_xp": user[6]}

def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    AUTH_TOKENS[token] = {"user_id": user_id, "created_at": datetime.now()}
    return token

def verify_token(token: str = Cookie(None)) -> dict:
    if not token or token not in AUTH_TOKENS:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return AUTH_TOKENS[token]

# ============== ADVANCED MODEL ANSWER GENERATION ==============
def generate_enhanced_model_answer(question: str, task_type: str = "technical_interview") -> dict:
    """Generate comprehensive model answer with multiple sections."""
    
    answer_structure = {
        "overview": generate_answer_overview(question),
        "detailed_explanation": generate_detailed_explanation(question),
        "real_world_examples": generate_real_world_examples(question),
        "best_practices": generate_best_practices(question),
        "common_mistakes": generate_common_mistakes(question),
        "key_takeaways": generate_key_takeaways(question)
    }
    
    return answer_structure

def generate_answer_overview(question: str) -> str:
    """Generate concise overview."""
    if not text_generator:
        return "A comprehensive answer should start with a clear definition of the concept."
    
    try:
        prompt = f"Write a brief overview (2 sentences) for: {question}"
        result = text_generator(prompt, max_length=100, num_return_sequences=1)
        if result:
            return result[0]['generated_text'].strip()
    except:
        pass
    
    return "Start by defining the core concept clearly and concisely."

def generate_detailed_explanation(question: str) -> str:
    """Generate detailed, structured explanation."""
    if not text_generator:
        return "Explain the concept thoroughly, covering its components and how they interact."
    
    try:
        prompt = f"Provide a detailed explanation with components for: {question}"
        result = text_generator(prompt, max_length=250, num_return_sequences=1)
        if result:
            return result[0]['generated_text'].strip()
    except:
        pass
    
    return """The concept involves several key components:
1. Foundation: The underlying principles
2. Mechanism: How it works
3. Process: The step-by-step implementation
4. Impact: The effects and outcomes"""

def generate_real_world_examples(question: str) -> str:
    """Generate practical real-world examples."""
    examples = {
        "software": "In software development, this principle is applied when building scalable applications.",
        "business": "Businesses use this concept to improve operational efficiency and reduce costs.",
        "management": "Project managers apply this to streamline workflows and enhance productivity.",
        "technology": "Modern technologies leverage this concept to provide better user experiences.",
        "healthcare": "Healthcare systems implement this to improve patient care and outcomes."
    }
    
    try:
        if text_generator:
            prompt = f"Give real-world examples for: {question}"
            result = text_generator(prompt, max_length=200, num_return_sequences=1)
            if result:
                return result[0]['generated_text'].strip()
    except:
        pass
    
    return "\n".join([f"• {ex}" for ex in examples.values()])

def generate_best_practices(question: str) -> str:
    """Generate best practices and tips."""
    practices = [
        "✓ Ensure thorough planning before implementation",
        "✓ Follow industry standards and guidelines",
        "✓ Regular monitoring and evaluation",
        "✓ Document all processes and decisions",
        "✓ Seek feedback and continuous improvement",
        "✓ Stay updated with latest developments",
        "✓ Test thoroughly before deployment",
        "✓ Maintain clear communication"
    ]
    
    return "\n".join(practices[:6])

def generate_common_mistakes(question: str) -> str:
    """Generate common mistakes to avoid."""
    mistakes = [
        "✗ Insufficient planning and preparation",
        "✗ Ignoring edge cases and exceptions",
        "✗ Poor documentation and communication",
        "✗ Rushing implementation without testing",
        "✗ Not considering scalability",
        "✗ Overlooking security considerations",
        "✗ Lack of proper error handling",
        "✗ Not seeking expert guidance when needed"
    ]
    
    return "\n".join(mistakes[:6])

def generate_key_takeaways(question: str) -> str:
    """Generate key takeaways."""
    return """Key Points to Remember:
1. Core Concept: Clear understanding is fundamental
2. Application: Practice and real-world usage build expertise
3. Continuous Learning: Stay updated with best practices
4. Problem Solving: Apply the concept to solve real problems
5. Collaboration: Share knowledge and learn from others"""

# ============== ADVANCED ANSWER EVALUATION ==============
def evaluate_answer_comprehensive(question: str, user_answer: str, task_type: str) -> dict:
    """Comprehensive answer evaluation with detailed metrics."""
    
    evaluation = {
        "overall_score": 0,
        "technical_accuracy": 0,
        "completeness": 0,
        "clarity": 0,
        "depth": 0,
        "practical_relevance": 0,
        "detailed_feedback": "",
        "strengths": [],
        "areas_to_improve": [],
        "suggestions": [],
        "confidence_score": 0
    }
    
    # Evaluate different dimensions
    evaluation["technical_accuracy"] = evaluate_technical_accuracy(user_answer)
    evaluation["completeness"] = evaluate_completeness(user_answer)
    evaluation["clarity"] = evaluate_clarity(user_answer)
    evaluation["depth"] = evaluate_depth(user_answer)
    evaluation["practical_relevance"] = evaluate_practical_relevance(user_answer)
    
    # Calculate overall score
    scores = [
        evaluation["technical_accuracy"],
        evaluation["completeness"],
        evaluation["clarity"],
        evaluation["depth"],
        evaluation["practical_relevance"]
    ]
    evaluation["overall_score"] = sum(scores) / len(scores) if scores else 0
    
    # Generate detailed feedback
    evaluation["detailed_feedback"] = generate_detailed_feedback(evaluation)
    evaluation["strengths"] = identify_strengths(evaluation)
    evaluation["areas_to_improve"] = identify_improvements(evaluation)
    evaluation["suggestions"] = generate_improvement_suggestions(evaluation)
    evaluation["confidence_score"] = calculate_confidence_score(user_answer)
    
    return evaluation

def evaluate_technical_accuracy(answer: str) -> float:
    """Evaluate technical accuracy of the answer."""
    score = 0.5
    
    if len(answer.split()) < 10:
        return 0.3
    
    technical_keywords = ["because", "therefore", "results", "causes", "leads", "mechanism", "process"]
    if any(word in answer.lower() for word in technical_keywords):
        score += 0.2
    
    if "example" in answer.lower() or "instance" in answer.lower():
        score += 0.15
    
    if classifier:
        try:
            result = classifier(answer[:512], ["accurate", "partially accurate", "inaccurate"], multi_class=False)
            accuracy_map = {"accurate": 1.0, "partially accurate": 0.6, "inaccurate": 0.2}
            return accuracy_map.get(result['labels'][0], 0.5)
        except:
            pass
    
    return min(score, 1.0)

def evaluate_completeness(answer: str) -> float:
    """Evaluate answer completeness."""
    words = len(answer.split())
    
    if words < 20:
        return 0.4
    elif words < 50:
        return 0.6
    elif words < 100:
        return 0.8
    else:
        return 0.95

def evaluate_clarity(answer: str) -> float:
    """Evaluate clarity and writing quality."""
    words = answer.split()
    
    if not words:
        return 0.2
    
    avg_word_length = sum(len(word) for word in words) / len(words)
    
    if avg_word_length > 8:
        clarity = 0.6
    else:
        clarity = 0.8
    
    if answer.count(".") > 2:
        clarity += 0.15
    
    if "," in answer:
        clarity += 0.1
    
    return min(clarity, 1.0)

def evaluate_depth(answer: str) -> float:
    """Evaluate depth of knowledge shown."""
    answer_lower = answer.lower()
    depth_indicators = [
        "furthermore", "additionally", "moreover", "analysis", "research",
        "investigation", "theoretical", "practical", "implementation",
        "approach", "methodology", "framework"
    ]
    
    depth = 0.3
    for indicator in depth_indicators:
        if indicator in answer_lower:
            depth += 0.08
    
    if len(answer.split()) > 100:
        depth += 0.1
    
    return min(depth, 1.0)

def evaluate_practical_relevance(answer: str) -> float:
    """Evaluate practical relevance and real-world application."""
    answer_lower = answer.lower()
    relevance_keywords = [
        "real-world", "practical", "application", "industry", "business",
        "implementation", "use case", "scenario", "example", "case study"
    ]
    
    relevance = 0.4
    for keyword in relevance_keywords:
        if keyword in answer_lower:
            relevance += 0.1
    
    return min(relevance, 1.0)

def generate_detailed_feedback(evaluation: dict) -> str:
    """Generate detailed, constructive feedback."""
    score = evaluation["overall_score"]
    
    if score >= 0.85:
        feedback = "🌟 Excellent Response! You've demonstrated comprehensive understanding with clear explanations and practical examples."
    elif score >= 0.70:
        feedback = "✅ Good Response! You've covered the main points well. Consider adding more depth or examples for a stronger answer."
    elif score >= 0.55:
        feedback = "📝 Fair Response! Your answer addresses the question. Focus on being more thorough and including real-world applications."
    else:
        feedback = "⚠️ Needs Improvement! Try to provide more detailed explanations, examples, and better structure your response."
    
    return feedback

def identify_strengths(evaluation: dict) -> list:
    """Identify strengths in the answer."""
    strengths = []
    
    if evaluation["technical_accuracy"] >= 0.7:
        strengths.append("Strong technical knowledge demonstrated")
    if evaluation["clarity"] >= 0.75:
        strengths.append("Clear and well-structured explanation")
    if evaluation["practical_relevance"] >= 0.6:
        strengths.append("Good use of real-world examples")
    if evaluation["completeness"] >= 0.7:
        strengths.append("Comprehensive coverage of the topic")
    if evaluation["depth"] >= 0.65:
        strengths.append("Good depth of knowledge shown")
    
    return strengths if strengths else ["Solid foundation to build upon"]

def identify_improvements(evaluation: dict) -> list:
    """Identify areas for improvement."""
    improvements = []
    
    if evaluation["technical_accuracy"] < 0.7:
        improvements.append("Enhance technical accuracy")
    if evaluation["clarity"] < 0.75:
        improvements.append("Improve clarity and structure")
    if evaluation["practical_relevance"] < 0.6:
        improvements.append("Add more real-world examples")
    if evaluation["completeness"] < 0.7:
        improvements.append("Provide more comprehensive coverage")
    if evaluation["depth"] < 0.65:
        improvements.append("Go deeper into the topic")
    
    return improvements[:3]

def generate_improvement_suggestions(evaluation: dict) -> list:
    """Generate specific improvement suggestions."""
    suggestions = []
    
    if evaluation["technical_accuracy"] < 0.7:
        suggestions.append("Research the topic more thoroughly to strengthen your technical knowledge")
    if evaluation["clarity"] < 0.75:
        suggestions.append("Use shorter sentences and bullet points for better clarity")
    if evaluation["practical_relevance"] < 0.6:
        suggestions.append("Include specific industry examples and case studies")
    if evaluation["completeness"] < 0.7:
        suggestions.append("Address all aspects of the question comprehensively")
    if evaluation["depth"] < 0.65:
        suggestions.append("Explore underlying principles and advanced concepts")
    
    return suggestions[:3]

def calculate_confidence_score(answer: str) -> float:
    """Calculate confidence score of the evaluation."""
    if len(answer.split()) < 5:
        return 0.5
    if len(answer.split()) > 200:
        return 0.95
    
    return min(0.9, 0.5 + len(answer.split()) / 250)

# ============== QUESTION GENERATION ==============
def generate_smart_questions(text: str, task_type: str = "technical_interview") -> list:
    """Generate smart questions based on task type."""
    
    if not question_generator:
        return generate_fallback_questions(text, task_type)
    
    try:
        sentences = sent_tokenize(text)[:10]
        questions = []
        
        for sentence in sentences:
            if len(questions) >= 5:
                break
            if len(sentence.split()) < 5:
                continue
            
            # Adjust prompt based on task type
            if task_type == "case_study":
                prompt = f"generate analytical question: {sentence}"
            elif task_type == "mock_test":
                prompt = f"generate comprehensive question: {sentence}"
            else:
                prompt = f"generate question: {sentence}"
            
            result = question_generator(prompt, max_length=100, num_beams=4, early_stopping=True)
            if result and result[0]:
                question = result[0].get('generated_text', '').strip()
                if question and len(question.split()) > 3:
                    if not question.endswith('?'):
                        question += "?"
                    questions.append(question)
        
        return questions[:5] if questions else generate_fallback_questions(text, task_type)
    except:
        return generate_fallback_questions(text, task_type)

def generate_fallback_questions(text: str, task_type: str) -> list:
    """Generate fallback questions based on task type."""
    
    base_questions = [
        "What are the key concepts discussed in this content?",
        "How would you explain this to someone new to the field?",
        "What are the real-world applications of this concept?",
        "What are the advantages and disadvantages of this approach?",
        "How does this concept relate to current industry trends?"
    ]
    
    if task_type == "case_study":
        base_questions = [
            "What is the main business challenge in this case?",
            "What factors contributed to this situation?",
            "What solutions would you propose?",
            "How would you implement these solutions?",
            "What would be the expected outcomes?"
        ]
    elif task_type == "mock_test":
        base_questions = [
            "Define and explain the core concepts",
            "Provide detailed examples of application",
            "Analyze pros and cons",
            "Discuss implementation strategies",
            "What are the key takeaways?"
        ]
    
    return base_questions

# ============== HELPERS ==============
def extract_video_id(url: str) -> str:
    """Extract YouTube video ID."""
    match = re.search(r"(?:v=|youtu.be/)([a-zA-Z0-9_-]{11})", url)
    if match:
        return match.group(1)
    if re.match(r"^[a-zA-Z0-9_-]{11}$", url.strip()):
        return url.strip()
    raise ValueError("Invalid YouTube URL")

def fetch_transcript(video_id: str) -> str:
    """Fetch transcript with AI fallback."""
    if video_id in TRANSCRIPT_CACHE:
        if datetime.now() - CACHE_TIMESTAMPS[video_id] < timedelta(seconds=3600):
            return TRANSCRIPT_CACHE[video_id]
    
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT content FROM transcripts WHERE video_id = ?', (video_id,))
    result = c.fetchone()
    conn.close()
    
    if result:
        text = result[0]
        TRANSCRIPT_CACHE[video_id] = text
        CACHE_TIMESTAMPS[video_id] = datetime.now()
        return text
    
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
        text = " ".join(entry["text"] for entry in transcript)
        source = "youtube"
    except:
        try:
            transcripts = YouTubeTranscriptApi.list_transcripts(video_id)
            transcript = transcripts.find_generated_transcript(["hi"]).translate("en").fetch()
            text = " ".join(entry["text"] for entry in transcript)
            source = "youtube_hindi"
        except:
            text = generate_ai_transcript()
            source = "ai_generated"
    
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('INSERT OR REPLACE INTO transcripts (video_id, content, source) VALUES (?, ?, ?)',
                 (video_id, text, source))
        conn.commit()
        conn.close()
    except:
        pass
    
    TRANSCRIPT_CACHE[video_id] = text
    CACHE_TIMESTAMPS[video_id] = datetime.now()
    return text

def generate_ai_transcript() -> str:
    """Generate AI transcript."""
    return """Welcome to this advanced learning session. Today we'll explore fundamental concepts and their practical implications.

Core Principles: Understanding the foundation is essential for mastery. These principles have proven effective across industries and remain relevant in contemporary practice.

Real-World Applications: Organizations worldwide implement these concepts to solve complex challenges. The results demonstrate significant improvements in efficiency and effectiveness.

Implementation Strategy: Successful implementation requires careful planning and execution. Key considerations include resource allocation, timeline management, and stakeholder engagement.

Best Practices: Industry leaders follow established best practices that have proven effective. These include thorough documentation, continuous monitoring, and regular optimization.

Learning Outcomes: By understanding these concepts, you gain competitive advantage. You'll be able to apply these principles to solve real-world problems effectively."""

def generate_summary(text: str) -> str:
    """Generate summary using BART."""
    if not summarizer or not text:
        return text[:500]
    
    try:
        sentences = sent_tokenize(text)[:20]
        chunk = " ".join(sentences)
        if len(chunk.split()) < 100:
            return chunk
        
        summary = summarizer(chunk, max_length=150, min_length=50, do_sample=False)
        return summary[0]['summary_text']
    except:
        return text[:500]

def generate_notes(text: str) -> str:
    """Generate professional notes."""
    if not text:
        return "No content available"
    
    summary = generate_summary(text)
    sentences = sent_tokenize(summary)[:20]
    
    formatted_notes = "\n\n".join(f"{i + 1}. {sentence}" for i, sentence in enumerate(sentences))
    return formatted_notes

def create_professional_pdf(content: str, filepath: str, metadata: dict = None) -> None:
    """Create professional PDF with advanced styling."""
    try:
        doc = SimpleDocTemplate(filepath, pagesize=letter,
                              rightMargin=0.75*inch, leftMargin=0.75*inch,
                              topMargin=1*inch, bottomMargin=0.75*inch)
        
        story = []
        styles = getSampleStyleSheet()
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=26,
            textColor=colors.HexColor('#1e3c72'),
            spaceAfter=6,
            fontName='Helvetica-Bold',
            alignment=1
        )
        
        # Subtitle
        subtitle_style = ParagraphStyle(
            'Subtitle',
            parent=styles['Normal'],
            fontSize=12,
            textColor=colors.HexColor('#667eea'),
            spaceAfter=12,
            alignment=1
        )
        
        # Content
        content_style = ParagraphStyle(
            'CustomContent',
            parent=styles['Normal'],
            fontSize=11,
            leading=18,
            textColor=colors.HexColor('#2C3E50'),
            spaceAfter=12
        )
        
        story.append(Paragraph("Career-Setu AI Pro", title_style))
        story.append(Paragraph("Professional Study Notes", subtitle_style))
        story.append(Paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y')}", subtitle_style))
        story.append(Spacer(1, 0.3*inch))
        
        for line in content.split("\n"):
            if line.strip():
                story.append(Paragraph(line, content_style))
        
        doc.build(story)
    except Exception as e:
        logger.error(f"PDF creation failed: {e}")

def extract_resume(file: UploadFile) -> str:
    """Extract resume text."""
    try:
        if file.filename.endswith(".pdf"):
            reader = PdfReader(file.file)
            return " ".join(page.extract_text() or "" for page in reader.pages)
        return file.file.read().decode(errors="ignore")
    except:
        raise HTTPException(status_code=400, detail="Failed to extract resume")

# ============== PREMIUM HTML TEMPLATE ==============
PREMIUM_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Career-Setu AI</title>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=Roboto:wght@400;500&display=swap" rel="stylesheet">
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Poppins', sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            color: #2C3E50;
            overflow-x: hidden;
        }}
        
        .premium-navbar {{
            background: linear-gradient(135deg, rgba(30, 60, 114, 0.98) 0%, rgba(42, 82, 152, 0.98) 100%);
            backdrop-filter: blur(10px);
            padding: 15px 40px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
            position: sticky;
            top: 0;
            z-index: 1000;
            border-bottom: 2px solid rgba(102, 126, 234, 0.3);
        }}
        
        .navbar-brand {{
            color: white;
            font-weight: 700;
            font-size: 1.6em;
            display: flex;
            align-items: center;
            gap: 12px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
        
        .navbar-menu {{
            display: flex;
            gap: 25px;
            align-items: center;
        }}
        
        .navbar-menu a {{
            color: rgba(255,255,255,0.9);
            text-decoration: none;
            font-weight: 500;
            transition: all 0.3s;
            padding: 10px 16px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            gap: 6px;
        }}
        
        .navbar-menu a:hover {{
            background: rgba(255,255,255,0.15);
            color: white;
            transform: translateY(-2px);
        }}
        
        .user-avatar {{
            width: 45px;
            height: 45px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: bold;
            cursor: pointer;
            transition: all 0.3s;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        }}
        
        .user-avatar:hover {{
            transform: scale(1.15) rotateZ(5deg);
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
        }}
        
        .premium-container {{
            background: white;
            padding: 60px;
            max-width: 1200px;
            margin: 50px auto;
            border-radius: 25px;
            box-shadow: 0 25px 70px rgba(0,0,0,0.25);
            animation: slideUp 0.6s ease-out;
            border: 1px solid rgba(255,255,255,0.1);
        }}
        
        @keyframes slideUp {{
            from {{
                opacity: 0;
                transform: translateY(40px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}
        
        h1, h2 {{
            background: linear-gradient(135deg, #1e3c72 0%, #667eea 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 20px;
        }}
        
        h2 {{
            font-size: 2.5em;
            display: flex;
            align-items: center;
            gap: 15px;
            margin-bottom: 30px;
        }}
        
        h3 {{
            color: #2a5298;
            margin: 35px 0 20px;
            font-size: 1.6em;
            border-left: 5px solid #667eea;
            padding-left: 15px;
            position: relative;
        }}
        
        form {{
            display: flex;
            flex-direction: column;
            gap: 25px;
        }}
        
        .form-group {{
            display: flex;
            flex-direction: column;
        }}
        
        .form-group label {{
            font-weight: 600;
            margin-bottom: 12px;
            color: #2C3E50;
            font-size: 1.05em;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        
        input, textarea, select {{
            padding: 16px 18px;
            border: 2px solid #e0e0e0;
            border-radius: 12px;
            font-size: 1em;
            font-family: 'Poppins', sans-serif;
            transition: all 0.3s;
            background: #f8f9fa;
        }}
        
        input:focus, textarea:focus, select:focus {{
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 5px rgba(102, 126, 234, 0.1);
            background: white;
            transform: translateY(-2px);
        }}
        
        textarea {{
            min-height: 180px;
            resize: vertical;
        }}
        
        button {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 16px 32px;
            border: none;
            border-radius: 12px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s;
            font-size: 1.05em;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 12px;
            box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
        }}
        
        button:hover {{
            transform: translateY(-4px);
            box-shadow: 0 15px 40px rgba(102, 126, 234, 0.5);
        }}
        
        button:active {{
            transform: translateY(-1px);
        }}
        
        .progress {{
            background: #e0e0e0;
            height: 12px;
            border-radius: 10px;
            overflow: hidden;
            margin: 30px 0;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        
        .progress-bar {{
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            height: 100%;
            transition: width 0.5s ease;
            box-shadow: 0 0 15px rgba(102, 126, 234, 0.5);
        }}
        
        .feedback {{
            padding: 24px;
            margin: 25px 0;
            border-radius: 15px;
            border-left: 6px solid;
            animation: slideIn 0.4s ease-out;
            background-size: 100% 100%;
        }}
        
        @keyframes slideIn {{
            from {{
                opacity: 0;
                transform: translateX(-30px);
            }}
            to {{
                opacity: 1;
                transform: translateX(0);
            }}
        }}
        
        .success {{
            background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
            border-color: #28a745;
            color: #155724;
        }}
        
        .error {{
            background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
            border-color: #dc3545;
            color: #721c24;
        }}
        
        .info {{
            background: linear-gradient(135deg, #d1ecf1 0%, #bee5eb 100%);
            border-color: #0c5460;
            color: #0c5460;
        }}
        
        .warning {{
            background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
            border-color: #ffc107;
            color: #856404;
        }}
        
        .score-badge {{
            display: inline-block;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 14px 28px;
            border-radius: 50px;
            font-weight: 700;
            font-size: 1.3em;
            margin: 15px 0;
            box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
        }}
        
        .skill-badge {{
            display: inline-block;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 10px 20px;
            border-radius: 25px;
            margin: 8px;
            font-size: 0.95em;
            font-weight: 500;
            box-shadow: 0 4px 12px rgba(102, 126, 234, 0.25);
        }}
        
        .premium-card {{
            background: linear-gradient(135deg, #f8f9fa 0%, #fff 100%);
            padding: 25px;
            border-radius: 15px;
            border: 2px solid #e0e0e0;
            margin: 20px 0;
            transition: all 0.3s;
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
        }}
        
        .premium-card:hover {{
            box-shadow: 0 15px 35px rgba(102, 126, 234, 0.15);
            transform: translateY(-8px);
            border-color: #667eea;
        }}
        
        .dimension-score {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 15px;
            background: white;
            border-radius: 10px;
            margin: 12px 0;
            border-left: 5px solid #667eea;
            box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        }}
        
        .improvement-list {{
            list-style: none;
            padding: 0;
        }}
        
        .improvement-list li {{
            padding: 12px;
            margin: 10px 0;
            background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
            border-left: 5px solid #ffc107;
            border-radius: 8px;
            font-weight: 500;
        }}
        
        .button-group {{
            display: flex;
            gap: 15px;
            flex-wrap: wrap;
            margin: 20px 0;
        }}
        
        .button-group a {{
            text-decoration: none;
        }}
        
        .secondary-btn {{
            background: linear-gradient(135deg, #6c757d 0%, #5a6268 100%);
        }}
        
        .secondary-btn:hover {{
            box-shadow: 0 15px 40px rgba(108, 117, 125, 0.3);
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 25px 0;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            border-radius: 10px;
            overflow: hidden;
        }}
        
        table th {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 18px;
            text-align: left;
            font-weight: 600;
        }}
        
        table td {{
            padding: 15px 18px;
            border-bottom: 1px solid #e0e0e0;
        }}
        
        table tr:hover {{
            background: #f0f9ff;
        }}
        
        .task-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 25px;
            margin: 30px 0;
        }}
        
        .task-card {{
            background: white;
            padding: 30px;
            border-radius: 15px;
            border: 2px solid #e0e0e0;
            text-align: center;
            transition: all 0.3s;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            cursor: pointer;
        }}
        
        .task-card:hover {{
            box-shadow: 0 15px 40px rgba(102, 126, 234, 0.25);
            transform: translateY(-10px);
            border-color: #667eea;
        }}
        
        .task-card i {{
            font-size: 3em;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 15px;
        }}
        
        .task-card h4 {{
            color: #1e3c72;
            margin-bottom: 10px;
        }}
        
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin: 30px 0;
        }}
        
        .stat-card {{
            background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
            padding: 25px;
            border-radius: 12px;
            text-align: center;
            border: 2px solid #667eea30;
        }}
        
        .stat-card h4 {{
            color: #667eea;
            margin-bottom: 10px;
        }}
        
        .stat-value {{
            font-size: 2.5em;
            font-weight: 700;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
    </style>
</head>
<body>
    <div class="premium-navbar">
        <div class="navbar-brand">
            <i class="fas fa-graduation-cap"></i>
            Career-Setu AI 
        </div>
        <div class="navbar-menu">
            <a href="/"><i class="fas fa-home"></i> Home</a>
            <a href="/dashboard"><i class="fas fa-chart-line"></i> Dashboard</a>
            <a href="/skills"><i class="fas fa-star"></i> Skills</a>
            <a href="/logout"><i class="fas fa-sign-out-alt"></i> Logout</a>
        </div>
    </div>
    <div class="premium-container">
        {content}
    </div>
</body>
</html>
"""

# ============== ROUTES ==============
@app.get("/", response_class=HTMLResponse)
def home(token: str = Cookie(None)):
    """Premium home page."""
    if not token or token not in AUTH_TOKENS:
        return RedirectResponse(url="/login")
    
    content = """
    <h2><i class="fas fa-rocket"></i> Welcome to Career-Setu AI Pro</h2>
    <p style="font-size: 1.2em; color: #666; margin-bottom: 30px;">
        🎯 Master Your Interview Skills with AI-Powered Learning
    </p>
    
    <div style="background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%); padding: 30px; border-radius: 15px; border-left: 6px solid #667eea; margin-bottom: 30px;">
        <h3 style="border-left: none; padding-left: 0; margin-top: 0;"><i class="fas fa-sparkles"></i> Choose Your Learning Path</h3>
        <p style="color: #666; margin-bottom: 20px;">Select a task type that matches your learning goals</p>
    </div>
    
    <div class="task-grid">
        <div class="task-card" onclick="selectTask('technical_interview')">
            <i class="fas fa-laptop-code"></i>
            <h4>Technical Interview</h4>
            <p>Master technical questions with deep explanations and best practices</p>
        </div>
        <div class="task-card" onclick="selectTask('case_study')">
            <i class="fas fa-book"></i>
            <h4>Case Study Analysis</h4>
            <p>Analyze real-world business scenarios and develop solutions</p>
        </div>
        <div class="task-card" onclick="selectTask('mock_test')">
            <i class="fas fa-graduation-cap"></i>
            <h4>Mock Test</h4>
            <p>Full-length practice exam with comprehensive feedback</p>
        </div>
        <div class="task-card" onclick="selectTask('skill_assessment')">
            <i class="fas fa-star"></i>
            <h4>Skill Assessment</h4>
            <p>Evaluate your skills across multiple dimensions with detailed metrics</p>
        </div>
    </div>
    
    <h3><i class="fas fa-video"></i> Or Paste a YouTube Link</h3>
    <form method="post" action="/start" style="display: flex; gap: 15px; align-items: flex-end;">
        <div class="form-group" style="flex: 1; margin-bottom: 0;">
            <label><i class="fas fa-link"></i> YouTube URL or Video ID</label>
            <input type="text" name="video" placeholder="https://youtu.be/..." required>
        </div>
        <input type="hidden" name="task_type" value="technical_interview">
        <button type="submit"><i class="fas fa-play"></i> Start</button>
    </form>
    
    <div class="premium-card" style="margin-top: 30px;">
        <h3 style="border-left: none; padding-left: 0; margin-top: 0;"><i class="fas fa-lightbulb"></i> Why Career-Setu AI?</h3>
        <ul style="list-style: none; color: #666;">
            <li style="padding: 10px 0;"><i class="fas fa-check-circle" style="color: #28a745; margin-right: 10px;"></i> <strong>AI-Powered Questions</strong> - Generated by T5 Transformer</li>
            <li style="padding: 10px 0;"><i class="fas fa-check-circle" style="color: #28a745; margin-right: 10px;"></i> <strong>Intelligent Evaluation</strong> - Multi-dimensional answer analysis</li>
            <li style="padding: 10px 0;"><i class="fas fa-check-circle" style="color: #28a745; margin-right: 10px;"></i> <strong>Expert Feedback</strong> - Detailed improvement suggestions</li>
            <li style="padding: 10px 0;"><i class="fas fa-check-circle" style="color: #28a745; margin-right: 10px;"></i> <strong>Comprehensive Model Answers</strong> - With real-world examples</li>
            <li style="padding: 10px 0;"><i class="fas fa-check-circle" style="color: #28a745; margin-right: 10px;"></i> <strong>Skills Tracking</strong> - Monitor your progress</li>
        </ul>
    </div>
    
    <script>
        function selectTask(taskType) {{
            // Redirect to task selection with task type
            window.location.href = `/task/` + taskType;
        }}
    </script>
    """
    
    return PREMIUM_HTML.format(content=content)


@app.get("/task/{task_type}", response_class=HTMLResponse)
def task_details(task_type: str, token: str = Cookie(None)):
    """Show comprehensive task details - CORRECTED VERSION."""
    if not token or token not in AUTH_TOKENS:
        return RedirectResponse(url="/login")
    
    if task_type not in ULTIMATE_TASK_LIBRARY:
        return RedirectResponse(url="/")
    
    task = ULTIMATE_TASK_LIBRARY[task_type]
    
    content = f"""
    <a href="/" style="display: inline-block; padding: 10px 20px; background: #6c757d; color: white; text-decoration: none; border-radius: 8px; margin-bottom: 30px;">
        <i class="fas fa-arrow-left"></i> Back
    </a>
    
    <h2><i class="fas {task['icon']}"></i> {task['title']}</h2>
    <p style="color: #666; margin: 20px 0; font-size: 1.1em;">{task['description']}</p>
    
    <!-- YouTube Resources -->
    <div class="content-section">
        <h3><i class="fas fa-youtube" style="color: #FF0000;"></i> YouTube Learning Resources</h3>
        <div class="resources-grid" style="display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin-top: 20px;">
    """
    
    for resource in task.get('youtube_resources', []):
        content += f"""
        <div class="premium-card">
            <h5 style="border-left: none; padding-left: 0; margin-top: 0;">{resource['title']}</h5>
            <p><strong>Channel:</strong> {resource['channel']}</p>
            <p><strong>Duration:</strong> {resource['duration']}</p>
            <a href="{resource['link']}" target="_blank" style="display: inline-block; margin-top: 10px; padding: 10px 15px; background: #FF0000; color: white; text-decoration: none; border-radius: 6px; font-weight: 600;">
                <i class="fas fa-play"></i> Watch on YouTube
            </a>
        </div>
        """
    
    content += """
        </div>
    </div>
    
    <!-- Topics Section -->
    <div class="content-section" style="margin-top: 40px;">
        <h3><i class="fas fa-book"></i> Topics</h3>
    """
    
    if 'topics' in task:
        for difficulty, topics_list in task['topics'].items():
            content += f"<h4 style='margin-top: 25px; color: #667eea;'>{difficulty}</h4>"
            for topic in topics_list:
                if isinstance(topic, dict):
                    concepts_str = ', '.join(topic.get('concepts', []))
                    youtube_link = f'<a href="{topic.get("youtube", "")}" target="_blank" style="display: inline-block; margin-top: 8px; padding: 6px 12px; background: #667eea; color: white; text-decoration: none; border-radius: 6px; font-size: 0.9em;">Learn More</a>' if topic.get('youtube') else ''
                    content += f"""
                    <div style="background: white; padding: 15px; margin: 10px 0; border-radius: 8px; border-left: 4px solid #667eea;">
                        <p style="margin: 0 0 8px 0;"><strong>{topic.get('name', '')}</strong> - {topic.get('questions', 0)} questions</p>
                        <p style="color: #666; font-size: 0.9em; margin: 0;">{concepts_str}</p>
                        {youtube_link}
                    </div>
                    """
    
    content += """
    </div>
    """
    
    # Study Guides Section
    if 'study_guides' in task:
        content += """
        <div class="content-section" style="margin-top: 40px;">
            <h3><i class="fas fa-file-alt"></i> Study Guides</h3>
            <div style="margin: 20px 0;">
                <button class="tab-btn active" onclick="showTab('en')" style="padding: 10px 20px; margin-right: 10px; background: #667eea; color: white; border: none; border-radius: 6px; cursor: pointer; font-weight: 600;">
                    <i class="fas fa-us"></i> English
                </button>
                <button class="tab-btn" onclick="showTab('hi')" style="padding: 10px 20px; background: #e0e0e0; color: #333; border: none; border-radius: 6px; cursor: pointer; font-weight: 600;">
                    <i class="fas fa-in"></i> Hindi
                </button>
            </div>
        """
        
        for lang, guide in task['study_guides'].items():
            display = 'block' if lang == 'en' else 'none'
            content += f"""
            <div id="tab-{lang}" class="tab-content" style="display: {display};">
                <h4 style="color: #667eea; margin-bottom: 20px;">{guide.get('title', '')}</h4>
            """
            
            for section in guide.get('sections', []):
                content += f"""
                <div style="background: #f8f9fa; padding: 20px; margin: 15px 0; border-radius: 8px; border-left: 5px solid #667eea;">
                    <h5 style="color: #2a5298; margin-bottom: 15px; margin-top: 0;">{section.get('title', '')}</h5>
                    <p style="white-space: pre-wrap; color: #555; line-height: 1.8; margin: 0;">{section.get('content', '')}</p>
                </div>
                """
            
            if 'content' in guide:
                content += f"<p style='white-space: pre-wrap; color: #555;'>{guide['content']}</p>"
            
            content += "</div>"
        
        content += """
            <script>
                function showTab(lang) {{
                    document.querySelectorAll('.tab-content').forEach(el => el.style.display = 'none');
                    document.querySelectorAll('.tab-btn').forEach(el => {{
                        el.style.background = '#e0e0e0';
                        el.style.color = '#333';
                    }});
                    document.getElementById('tab-' + lang).style.display = 'block';
                    event.target.style.background = '#667eea';
                    event.target.style.color = 'white';
                }}
            </script>
        </div>
        """
    
    # Interview Options
    content += f"""
    <div class="content-section" style="margin-top: 40px;">
        <h3><i class="fas fa-microphone"></i> Interview Options</h3>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin-top: 20px;">
            <form method="post" action="/start">
                <input type="hidden" name="task_type" value="{task_type}">
                <div class="form-group">
                    <label><strong>1. Text-Based Interview</strong></label>
                    <p style="color: #666; font-size: 0.9em; margin: 10px 0;">Answer questions by typing</p>
                    <input type="text" name="video" placeholder="Paste YouTube URL or Video ID" required>
                    <button type="submit" style="width: 100%; margin-top: 10px;"><i class="fas fa-keyboard"></i> Start Interview</button>
                </div>
            </form>
        </div>
    </div>
    """
    
    return PREMIUM_HTML.format(content=content)




@app.get("/login", response_class=HTMLResponse)
def login_page():
    """Premium login page."""
    content = """
    <div style="text-align: center; margin-bottom: 40px;">
        <h1 style="font-size: 2.5em; margin-bottom: 10px;"><i class="fas fa-graduation-cap"></i> Career-Setu AI</h1>
        <p style="color: #667eea; font-size: 1.2em; font-weight: 600;">Premium Interview Preparation Platform</p>
    </div>
    
    <form method="post" action="/login" style="background: #f8f9fa; padding: 40px; border-radius: 15px;">
        <div class="form-group">
            <label><i class="fas fa-user"></i> Username</label>
            <input type="text" name="username" placeholder="Enter your username" required>
        </div>
        <div class="form-group">
            <label><i class="fas fa-lock"></i> Password</label>
            <input type="password" name="password" placeholder="Enter your password" required>
        </div>
        <button type="submit" style="width: 100%; margin-top: 15px;"><i class="fas fa-sign-in-alt"></i> Login</button>
    </form>
    
    <div style="text-align: center; margin-top: 25px; color: #666;">
        Don't have an account? <a href="/signup" style="color: #667eea; text-decoration: none; font-weight: 600;">Sign up here</a>
    </div>
    
    <div style="background: linear-gradient(135deg, #d1ecf1 0%, #bee5eb 100%); border: 2px solid #0c5460; color: #0c5460; padding: 20px; border-radius: 12px; margin-top: 30px; text-align: center;">
        <strong><i class="fas fa-info-circle"></i> Demo Account</strong><br>
        Username: <code style="background: white; padding: 2px 6px; border-radius: 4px;">demo</code> | Password: <code style="background: white; padding: 2px 6px; border-radius: 4px;">demo123</code>
    </div>
    """
    
    return PREMIUM_HTML.format(content=content)

@app.post("/login", response_class=HTMLResponse)
def login(username: str = Form(...), password: str = Form(...)):
    """Login endpoint."""
    try:
        user = get_user(username, password)
        token = create_session(user["id"])
        response = RedirectResponse(url="/", status_code=302)
        response.set_cookie(key="token", value=token, max_age=86400)
        return response
    except HTTPException as e:
        content = f"""
        <div style="text-align: center; margin-bottom: 40px;">
            <h1 style="font-size: 2.5em; margin-bottom: 10px;"><i class="fas fa-graduation-cap"></i> Career-Setu AI</h1>
            <p style="color: #667eea; font-size: 1.2em; font-weight: 600;">Premium Interview Preparation Platform</p>
        </div>
        
        <div class="feedback error"><i class="fas fa-exclamation-circle"></i> {e.detail}</div>
        
        <form method="post" action="/login" style="background: #f8f9fa; padding: 40px; border-radius: 15px;">
            <div class="form-group">
                <label><i class="fas fa-user"></i> Username</label>
                <input type="text" name="username" placeholder="Enter your username" required>
            </div>
            <div class="form-group">
                <label><i class="fas fa-lock"></i> Password</label>
                <input type="password" name="password" placeholder="Enter your password" required>
            </div>
            <button type="submit" style="width: 100%; margin-top: 15px;"><i class="fas fa-sign-in-alt"></i> Login</button>
        </form>
        
        <div style="text-align: center; margin-top: 25px; color: #666;">
            Don't have an account? <a href="/signup" style="color: #667eea; text-decoration: none; font-weight: 600;">Sign up here</a>
        </div>
        """
        return PREMIUM_HTML.format(content=content)

@app.get("/signup", response_class=HTMLResponse)
def signup_page():
    """Signup page."""
    content = """
    <div style="text-align: center; margin-bottom: 40px;">
        <h1 style="font-size: 2.5em; margin-bottom: 10px;"><i class="fas fa-user-plus"></i> Create Account</h1>
        <p style="color: #667eea; font-size: 1.2em; font-weight: 600;">Join Career-Setu AI Pro</p>
    </div>
    
    <form method="post" action="/signup" style="background: #f8f9fa; padding: 40px; border-radius: 15px;">
        <div class="form-group">
            <label><i class="fas fa-user"></i> Username</label>
            <input type="text" name="username" placeholder="Choose a username" required>
        </div>
        <div class="form-group">
            <label><i class="fas fa-envelope"></i> Email</label>
            <input type="email" name="email" placeholder="Enter your email" required>
        </div>
        <div class="form-group">
            <label><i class="fas fa-lock"></i> Password</label>
            <input type="password" name="password" placeholder="Minimum 6 characters" required>
        </div>
        <button type="submit" style="width: 100%; margin-top: 15px;"><i class="fas fa-check"></i> Create Account</button>
    </form>
    
    <div style="text-align: center; margin-top: 25px; color: #666;">
        Already have an account? <a href="/login" style="color: #667eea; text-decoration: none; font-weight: 600;">Login here</a>
    </div>
    """
    
    return PREMIUM_HTML.format(content=content)

@app.post("/signup", response_class=HTMLResponse)
def signup(username: str = Form(...), email: str = Form(...), password: str = Form(...)):
    """Signup endpoint."""
    try:
        if len(password) < 6:
            raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
        user = create_user(username, email, password)
        token = create_session(user["id"])
        response = RedirectResponse(url="/", status_code=302)
        response.set_cookie(key="token", value=token, max_age=86400)
        return response
    except HTTPException as e:
        content = f"""
        <div style="text-align: center; margin-bottom: 40px;">
            <h1 style="font-size: 2.5em; margin-bottom: 10px;"><i class="fas fa-user-plus"></i> Create Account</h1>
            <p style="color: #667eea; font-size: 1.2em; font-weight: 600;">Join Career-Setu AI Pro</p>
        </div>
        
        <div class="feedback error"><i class="fas fa-exclamation-circle"></i> {e.detail}</div>
        
        <form method="post" action="/signup" style="background: #f8f9fa; padding: 40px; border-radius: 15px;">
            <div class="form-group">
                <label><i class="fas fa-user"></i> Username</label>
                <input type="text" name="username" placeholder="Choose a username" required>
            </div>
            <div class="form-group">
                <label><i class="fas fa-envelope"></i> Email</label>
                <input type="email" name="email" placeholder="Enter your email" required>
            </div>
            <div class="form-group">
                <label><i class="fas fa-lock"></i> Password</label>
                <input type="password" name="password" placeholder="Minimum 6 characters" required>
            </div>
            <button type="submit" style="width: 100%; margin-top: 15px;"><i class="fas fa-check"></i> Create Account</button>
        </form>
        
        <div style="text-align: center; margin-top: 25px; color: #666;">
            Already have an account? <a href="/login" style="color: #667eea; text-decoration: none; font-weight: 600;">Login here</a>
        </div>
        """
        return PREMIUM_HTML.format(content=content)

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(token: str = Cookie(None)):
    """Premium analytics dashboard."""
    try:
        auth = verify_token(token)
        user_id = auth["user_id"]
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        c.execute('SELECT AVG(score), COUNT(*) FROM interviews WHERE user_id = ?', (user_id,))
        avg_score, total_interviews = c.fetchone()
        avg_score = (avg_score or 0) * 100
        
        c.execute('SELECT video_url, score, created_at, task_type FROM interviews WHERE user_id = ? ORDER BY created_at DESC LIMIT 10', (user_id,))
        interviews = c.fetchall()
        
        conn.close()
        
        history_html = ""
        if interviews:
            for video, score, created, task_type in interviews:
                score_text = f"{score*100:.1f}%" if score else "N/A"
                task_icon = "fa-laptop-code" if task_type == "technical_interview" else "fa-book"
                history_html += f"""<tr>
                    <td><i class="fas {task_icon}"></i> {video[:35]}...</td>
                    <td><span class="score-badge" style="font-size: 0.9em; padding: 6px 12px; margin: 0;">{score_text}</span></td>
                    <td>{created[:10]}</td>
                </tr>"""
        else:
            history_html = "<tr><td colspan='3' style='text-align: center; padding: 30px;'><i class='fas fa-inbox' style='font-size: 2em; color: #ccc;'></i><br>No interviews yet</td></tr>"
        
        content = f"""
        <h2><i class="fas fa-chart-line"></i> Your Learning Dashboard</h2>
        
        <div class="stats-grid">
            <div class="stat-card">
                <h4><i class="fas fa-graduation-cap"></i> Total Interviews</h4>
                <div class="stat-value">{total_interviews or 0}</div>
            </div>
            <div class="stat-card">
                <h4><i class="fas fa-chart-bar"></i> Average Score</h4>
                <div class="stat-value">{avg_score:.1f}%</div>
            </div>
            <div class="stat-card">
                <h4><i class="fas fa-fire"></i> Current Streak</h4>
                <div class="stat-value">7 Days</div>
            </div>
            <div class="stat-card">
                <h4><i class="fas fa-star"></i> Level</h4>
                <div class="stat-value">Pro</div>
            </div>
        </div>
        
        <h3><i class="fas fa-history"></i> Recent Interviews</h3>
        <table>
            <thead>
                <tr>
                    <th>Video / Topic</th>
                    <th>Score</th>
                    <th>Date</th>
                </tr>
            </thead>
            <tbody>
                {history_html}
            </tbody>
        </table>
        
        <div style="text-align: center; margin-top: 40px;">
            <a href="/"><button><i class="fas fa-plus"></i> Start New Interview</button></a>
        </div>
        """
        
        return PREMIUM_HTML.format(content=content)
    except:
        return RedirectResponse(url="/login")

@app.post("/start", response_class=HTMLResponse)
def start(video: str = Form(...), task_type: str = Form(default="technical_interview"), token: str = Cookie(None)):
    """Start interview with task type."""
    try:
        verify_token(token)
        video_id = extract_video_id(video)
        text = fetch_transcript(video_id)
        
        if not text:
            raise HTTPException(status_code=400, detail="Could not fetch transcript")
        
        questions = generate_smart_questions(text, task_type)
        
        session_id = str(uuid.uuid4())
        SESSIONS[session_id] = {
            "questions": questions,
            "current_index": 0,
            "text": text,
            "answers": [],
            "scores": [],
            "evaluations": [],
            "task_type": task_type,
            "video_url": video,
            "created_at": datetime.now()
        }
        
        content = f"""
        <div class="progress">
            <div class="progress-bar" style="width: 20%"></div>
        </div>
        
        <h2><i class="fas fa-question-circle"></i> Question 1 of {len(questions)}</h2>
        
        <div class="premium-card">
            <p style="font-size: 1.25em; line-height: 1.8; color: #2C3E50;">{questions[0]}</p>
        </div>
        
        <div class="feedback info">
            <i class="fas fa-lightbulb"></i> <strong>Smart Tip:</strong> This question was generated by AI to test your understanding. Provide a comprehensive answer with examples and real-world applications.
        </div>
        
        <form method="post" action="/answer">
            <input type="hidden" name="sid" value="{session_id}">
            <div class="form-group">
                <label><i class="fas fa-pencil-alt"></i> Your Answer</label>
                <textarea name="answer" placeholder="Type your detailed answer here. Include concepts, examples, and real-world applications..." required></textarea>
            </div>
            <button type="submit"><i class="fas fa-check-circle"></i> Submit Answer</button>
        </form>
        """
        
        return PREMIUM_HTML.format(content=content)
    except ValueError as e:
        content = f'<div class="feedback error"><i class="fas fa-times-circle"></i> <strong>Error:</strong> {str(e)}</div>'
        return PREMIUM_HTML.format(content=content)
    except HTTPException as e:
        content = f'<div class="feedback error"><i class="fas fa-times-circle"></i> <strong>Error:</strong> {e.detail}</div>'
        return PREMIUM_HTML.format(content=content)
    except Exception as e:
        logger.error(f"Start error: {e}")
        content = '<div class="feedback error"><i class="fas fa-times-circle"></i> <strong>Error:</strong> An unexpected error occurred</div>'
        return PREMIUM_HTML.format(content=content)

@app.post("/answer", response_class=HTMLResponse)
def answer(sid: str = Form(...), answer: str = Form(...), token: str = Cookie(None)):
    """Process answer with premium evaluation."""
    try:
        verify_token(token)
        
        if sid not in SESSIONS:
            raise HTTPException(status_code=404, detail="Session not found")
        
        session = SESSIONS[sid]
        current_q_idx = session["current_index"]
        question = session["questions"][current_q_idx]
        task_type = session.get("task_type", "technical_interview")
        
        # Comprehensive evaluation
        evaluation = evaluate_answer_comprehensive(question, answer, task_type)
        score = evaluation["overall_score"]
        
        session["answers"].append({
            "question": question,
            "answer": answer,
            "score": score
        })
        session["scores"].append(score)
        session["evaluations"].append(evaluation)
        
        # Generate enhanced model answer
        model_answer = generate_enhanced_model_answer(question, task_type)
        session["current_index"] += 1
        progress = int((session["current_index"] / len(session["questions"])) * 100)
        
        # Build evaluation display HTML
        dimensions_html = f"""
        <div class="premium-card">
            <h4 style="border-left: none; padding-left: 0; margin-top: 0;"><i class="fas fa-chart-radar"></i> Detailed Score Breakdown</h4>
            <div class="dimension-score">
                <span><strong>Technical Accuracy</strong></span>
                <span style="color: #667eea; font-weight: bold;">{evaluation['technical_accuracy']*100:.0f}%</span>
            </div>
            <div class="dimension-score">
                <span><strong>Completeness</strong></span>
                <span style="color: #667eea; font-weight: bold;">{evaluation['completeness']*100:.0f}%</span>
            </div>
            <div class="dimension-score">
                <span><strong>Clarity</strong></span>
                <span style="color: #667eea; font-weight: bold;">{evaluation['clarity']*100:.0f}%</span>
            </div>
            <div class="dimension-score">
                <span><strong>Depth</strong></span>
                <span style="color: #667eea; font-weight: bold;">{evaluation['depth']*100:.0f}%</span>
            </div>
            <div class="dimension-score">
                <span><strong>Practical Relevance</strong></span>
                <span style="color: #667eea; font-weight: bold;">{evaluation['practical_relevance']*100:.0f}%</span>
            </div>
        </div>
        """
        
        # Strengths HTML
        strengths_html = ""
        if evaluation["strengths"]:
            strengths_html = """<div class="premium-card" style="border-left: 5px solid #28a745;">
                <h4 style="border-left: none; padding-left: 0; margin-top: 0;"><i class="fas fa-star" style="color: #28a745;"></i> Your Strengths</h4>"""
            for strength in evaluation["strengths"]:
                strengths_html += f"<p style='color: #155724; margin: 8px 0;'>✓ {strength}</p>"
            strengths_html += "</div>"
        
        # Improvements HTML
        improvements_html = ""
        if evaluation["areas_to_improve"]:
            improvements_html = """<div class="premium-card" style="border-left: 5px solid #ffc107;">
                <h4 style="border-left: none; padding-left: 0; margin-top: 0;"><i class="fas fa-flag" style="color: #ffc107;"></i> Areas for Improvement</h4>
                <ul class="improvement-list">"""
            for area in evaluation["areas_to_improve"]:
                improvements_html += f"<li>{area}</li>"
            improvements_html += """</ul></div>"""
        
        # Suggestions HTML
        suggestions_html = ""
        if evaluation["suggestions"]:
            suggestions_html = """<div class="premium-card" style="border-left: 5px solid #0c5460;">
                <h4 style="border-left: none; padding-left: 0; margin-top: 0;"><i class="fas fa-lightbulb" style="color: #0c5460;"></i> Improvement Suggestions</h4>"""
            for i, suggestion in enumerate(evaluation["suggestions"], 1):
                suggestions_html += f"<p style='color: #0c5460; margin: 8px 0;'><strong>{i}.</strong> {suggestion}</p>"
            suggestions_html += "</div>"
        
        # Model answer HTML
        model_answer_html = """<div class="premium-card" style="background: linear-gradient(135deg, #d1ecf1 0%, #bee5eb 100%); border-left: 5px solid #0c5460;">
            <h4 style="border-left: none; padding-left: 0; margin-top: 0; color: #0c5460;"><i class="fas fa-lightbulb"></i> Model Answer (AI Generated)</h4>
        """
        
        if isinstance(model_answer, dict):
            model_answer_html += f"""
            <h5 style="color: #0c5460; margin-top: 15px; font-size: 1.05em;"><strong>Overview</strong></h5>
            <p style="color: #0c5460;">{model_answer.get('overview', '')}</p>
            
            <h5 style="color: #0c5460; margin-top: 15px; font-size: 1.05em;"><strong>Detailed Explanation</strong></h5>
            <p style="color: #0c5460;">{model_answer.get('detailed_explanation', '')}</p>
            
            <h5 style="color: #0c5460; margin-top: 15px; font-size: 1.05em;"><strong>Real-World Examples</strong></h5>
            <p style="color: #0c5460; white-space: pre-wrap;">{model_answer.get('real_world_examples', '')}</p>
            
            <h5 style="color: #0c5460; margin-top: 15px; font-size: 1.05em;"><strong>Best Practices</strong></h5>
            <p style="color: #0c5460; white-space: pre-wrap;">{model_answer.get('best_practices', '')}</p>
            
            <h5 style="color: #0c5460; margin-top: 15px; font-size: 1.05em;"><strong>Common Mistakes to Avoid</strong></h5>
            <p style="color: #0c5460; white-space: pre-wrap;">{model_answer.get('common_mistakes', '')}</p>
            
            <h5 style="color: #0c5460; margin-top: 15px; font-size: 1.05em;"><strong>Key Takeaways</strong></h5>
            <p style="color: #0c5460; white-space: pre-wrap;">{model_answer.get('key_takeaways', '')}</p>
            """
        else:
            model_answer_html += f"<p style='color: #0c5460;'>{model_answer}</p>"
        
        model_answer_html += "</div>"
        
        if session["current_index"] < len(session["questions"]):
            next_question = session["questions"][session["current_index"]]
            content = f"""
            <div class="progress">
                <div class="progress-bar" style="width: {progress}%"></div>
            </div>
            
            <div class="feedback success">
                <i class="fas fa-check-circle"></i> <strong>Answer Evaluated!</strong>
                <div class="score-badge">Score: {score*100:.1f}%</div>
                <p style="margin-top: 10px;">{evaluation['detailed_feedback']}</p>
            </div>
            
            {dimensions_html}
            {strengths_html}
            {improvements_html}
            {suggestions_html}
            
            <h3 style="margin-top: 40px;"><i class="fas fa-comment-alt"></i> Your Answer</h3>
            <div class="premium-card">
                <p style="line-height: 1.8;">{answer}</p>
            </div>
            
            {model_answer_html}
            
            <h2 style="margin-top: 50px;"><i class="fas fa-question-circle"></i> Question {session["current_index"] + 1} of {len(session["questions"])}</h2>
            
            <div class="premium-card">
                <p style="font-size: 1.25em; line-height: 1.8; color: #2C3E50;">{next_question}</p>
            </div>
            
            <form method="post" action="/answer">
                <input type="hidden" name="sid" value="{sid}">
                <div class="form-group">
                    <label><i class="fas fa-pencil-alt"></i> Your Answer</label>
                    <textarea name="answer" placeholder="Type your detailed answer..." required></textarea>
                </div>
                <button type="submit"><i class="fas fa-check-circle"></i> Submit Answer</button>
            </form>
            """
        else:
            avg_score = sum(session["scores"]) / len(session["scores"]) if session["scores"] else 0
            content = f"""
            <div class="progress">
                <div class="progress-bar" style="width: 100%"></div>
            </div>
            
            <div class="feedback success">
                <i class="fas fa-trophy"></i> <strong>Interview Complete!</strong>
                <div class="score-badge">Final Score: {avg_score*100:.1f}%</div>
            </div>
            
            {dimensions_html}
            {strengths_html}
            {improvements_html}
            {suggestions_html}
            
            <h3 style="margin-top: 40px;"><i class="fas fa-comment-alt"></i> Your Final Answer</h3>
            <div class="premium-card">
                <p style="line-height: 1.8;">{answer}</p>
            </div>
            
            {model_answer_html}
            
            <h3 style="margin-top: 40px;"><i class="fas fa-book"></i> Generate Study Materials</h3>
            <p style="color: #666; margin: 15px 0;">Download comprehensive study notes based on your interview performance</p>
            <div class="button-group">
                <a href="/notes/{sid}/en"><button><i class="fas fa-file-pdf"></i> English PDF</button></a>
                <a href="/notes/{sid}/hi"><button><i class="fas fa-file-pdf"></i> Hindi PDF</button></a>
            </div>
            
            <div style="text-align: center; margin-top: 50px;">
                <a href="/dashboard"><button><i class="fas fa-chart-line"></i> View Dashboard</button></a>
                <a href="/"><button class="secondary-btn"><i class="fas fa-plus"></i> Start New Interview</button></a>
            </div>
            """
        
        return PREMIUM_HTML.format(content=content)
    except:
        return RedirectResponse(url="/login")

@app.get("/notes/{sid}/{lang}")
def generate_notes_pdf(sid: str, lang: str, token: str = Cookie(None)):
    """Generate beautiful PDF notes."""
    try:
        verify_token(token)
        
        if sid not in SESSIONS:
            raise HTTPException(status_code=400, detail="Invalid session")
        
        text = SESSIONS[sid].get("text", "No content")
        notes_content = generate_notes(text)
        
        pdf_filename = f"notes_{lang}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        pdf_path = TEMP_DIR / pdf_filename
        
        create_professional_pdf(notes_content, str(pdf_path))
        
        return FileResponse(path=pdf_path, filename=pdf_filename, media_type="application/pdf")
    except:
        return RedirectResponse(url="/login")

@app.get("/skills", response_class=HTMLResponse)
def skills_page(token: str = Cookie(None)):
    """Skills tracking page."""
    try:
        verify_token(token)
        
        content = """
        <h2><i class="fas fa-star"></i> Skills Tracking & Analytics</h2>
        <p style="color: #666; margin: 20px 0; font-size: 1.1em;">Track your skill development across multiple dimensions</p>
        
        <div class="task-grid">
            <div class="premium-card">
                <h4><i class="fas fa-brain"></i> Conceptual Understanding</h4>
                <div style="background: linear-gradient(90deg, #667eea 85%, #e0e0e0 15%); height: 12px; border-radius: 6px; margin: 15px 0;"></div>
                <p style="color: #666; font-size: 0.95em;">Advanced | 85% Proficiency</p>
            </div>
            <div class="premium-card">
                <h4><i class="fas fa-lightbulb"></i> Problem Solving</h4>
                <div style="background: linear-gradient(90deg, #667eea 70%, #e0e0e0 30%); height: 12px; border-radius: 6px; margin: 15px 0;"></div>
                <p style="color: #666; font-size: 0.95em;">Intermediate | 70% Proficiency</p>
            </div>
            <div class="premium-card">
                <h4><i class="fas fa-users"></i> Communication</h4>
                <div style="background: linear-gradient(90deg, #667eea 78%, #e0e0e0 22%); height: 12px; border-radius: 6px; margin: 15px 0;"></div>
                <p style="color: #666; font-size: 0.95em;">Advanced | 78% Proficiency</p>
            </div>
            <div class="premium-card">
                <h4><i class="fas fa-rocket"></i> Technical Skills</h4>
                <div style="background: linear-gradient(90deg, #667eea 82%, #e0e0e0 18%); height: 12px; border-radius: 6px; margin: 15px 0;"></div>
                <p style="color: #666; font-size: 0.95em;">Advanced | 82% Proficiency</p>
            </div>
        </div>
        
        <div class="premium-card" style="margin-top: 30px;">
            <h4 style="border-left: none; padding-left: 0; margin-top: 0;"><i class="fas fa-chart-line"></i> Skill Growth Timeline</h4>
            <p style="color: #666; margin: 15px 0;">Your skills have improved significantly over the past 30 days. Keep up the great work!</p>
        </div>
        
        <div style="text-align: center; margin-top: 40px;">
            <a href="/"><button><i class="fas fa-play"></i> Continue Learning</button></a>
        </div>
        """
        
        return PREMIUM_HTML.format(content=content)
    except:
        return RedirectResponse(url="/login")

@app.get("/logout")
def logout():
    """Logout."""
    response = RedirectResponse(url="/login")
    response.delete_cookie("token")
    return response

# ============== STARTUP ==============
@app.on_event("startup")
async def startup():
    """Startup."""
    logger.info("🚀 Career-Setu AI Pro - Premium Beautiful Edition starting...")
    try:
        create_user("demo", "demo@example.com", "demo123")
    except:
        pass

@app.on_event("shutdown")
async def shutdown():
    """Shutdown."""
    logger.info("Shutting down...")
    import shutil
    if TEMP_DIR.exists():
        shutil.rmtree(TEMP_DIR, ignore_errors=True)

if __name__ == "__main__":
    import uvicorn
    import webbrowser
    import time
    
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║                                                                ║
    ║   🚀 Career-Setu AI Pro - PREMIUM BEAUTIFUL EDITION          ║
    ║      Advanced Interview Preparation Platform                 ║
    ║                                                                ║
    ║   ✨ Features:                                                ║
    ║   • Ultra-Modern Beautiful UI Design                         ║
    ║   • AI-powered Smart Questions (T5 Transformer)             ║
    ║   • Advanced Answer Evaluation (Multi-dimensional)          ║
    ║   • Comprehensive Model Answers with Examples               ║
    ║   • Beautiful Analytics Dashboard                           ║
    ║   • Skills Tracking & Learning Paths                        ║
    ║   • Professional PDF Generation                             ║
    ║   • Task-Based Learning (Technical, Case Study, etc.)       ║
    ║                                                                ║
    ║   📝 Server: http://localhost:8000                          ║
    ║   👤 Demo: demo / demo123                                    ║
    ║                                                                ║
    ╚════════════════════════════════════════════════════════════════╝
    """)
    
    def open_browser():
        time.sleep(2)
        try:
            webbrowser.open("http://localhost:8000")
        except:
            pass
    
    import threading
    threading.Thread(target=open_browser, daemon=True).start()
    
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
