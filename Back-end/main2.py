import os
import json
import pickle
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional
import mysql.connector
import numpy as np
import cv2
import base64
from flask import Flask, request, jsonify, render_template_string
import insightface
from sklearn.metrics.pairwise import cosine_similarity

# LangChain imports
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferWindowMemory
from langchain.chains import ConversationalRetrievalChain

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
openai_api_key = "openai_api_key"

class FaceRecognitionRAG:
    def __init__(self, openai_api_key: str):
        """Initialize the RAG system for face recognition database queries"""
        self.openai_api_key = openai_api_key
        os.environ["OPENAI_API_KEY"] = openai_api_key
        
        # Database configuration - Fixed connection parameters
        self.db_config = {
            'host': 'localhost',
            'user': 'root',
            'password': 'sara',
            'database': 'facial_recognize',
            'autocommit': True,
            'auth_plugin': 'mysql_native_password'
        }
        
        # Initialize components
        try:
            self.embeddings = OpenAIEmbeddings()
            self.vectorstore = None
            self.qa_chain = None
            self.conversation_chain = None
            self.memory = ConversationBufferWindowMemory(
                k=5,
                memory_key="chat_history",
                return_messages=True
            )
            
            # Test database connection first
            if self.test_db_connection():
                self.setup_rag_system()
            else:
                logger.error("Failed to connect to database")
        except Exception as e:
            logger.error(f"Error initializing RAG system: {e}")
    
    def test_db_connection(self):
        """Test database connection"""
        try:
            connection = mysql.connector.connect(**self.db_config)
            connection.ping(reconnect=True)
            connection.close()
            logger.info("✅ Database connection test successful")
            return True
        except mysql.connector.Error as e:
            logger.error(f"❌ Database connection test failed: {e}")
            return False
        
    def get_db_connection(self):
        """Get database connection with retry logic"""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                connection = mysql.connector.connect(**self.db_config)
                connection.ping(reconnect=True)
                return connection
            except mysql.connector.Error as e:
                logger.error(f"Database connection attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    return None
        return None
    
    def fetch_database_content(self) -> Dict[str, Any]:
        """Fetch all relevant data from the face recognition database"""
        try:
            connection = self.get_db_connection()
            if not connection:
                logger.error("No database connection available")
                return {}
            
            cursor = connection.cursor()
            
            # Fetch registered faces data - FIXED column names
            cursor.execute('''
                SELECT id, name, registration_timestamp, quality_score, face_bbox
                FROM registered_faces 
                ORDER BY registration_timestamp ASC
            ''')
            faces_data = cursor.fetchall()
            
            # Fetch recognition logs
            cursor.execute('''
                SELECT id, person_name, confidence, similarity_score, 
                       recognition_timestamp, status, face_quality
                FROM recognition_log 
                ORDER BY recognition_timestamp DESC
                LIMIT 100
            ''')
            recognition_logs = cursor.fetchall()
            
            # Fetch statistics
            cursor.execute('SELECT COUNT(*) FROM registered_faces')
            total_faces = cursor.fetchone()[0]
            
            cursor.execute('SELECT COUNT(DISTINCT name) FROM registered_faces')
            unique_people = cursor.fetchone()[0]
            
            cursor.execute('SELECT COUNT(*) FROM recognition_log WHERE status = "SUCCESS"')
            successful_recognitions = cursor.fetchone()[0]
            
            connection.close()
            
            # Prepare structured data
            database_content = {
                'faces': faces_data,
                'recognition_logs': recognition_logs,
                'statistics': {
                    'total_faces': total_faces,
                    'unique_people': unique_people,
                    'successful_recognitions': successful_recognitions
                }
            }
            
            logger.info(f"✅ Fetched database content: {total_faces} faces, {len(recognition_logs)} logs")
            return database_content
            
        except Exception as e:
            logger.error(f"Error fetching database content: {e}")
            return {}
    
    def create_documents_from_data(self, database_content: Dict[str, Any]) -> List[Document]:
        """Convert database content into LangChain documents"""
        documents = []
        
        try:
            # Create documents for registered faces
            if 'faces' in database_content:
                for i, (face_id, name, reg_timestamp, quality_score, face_bbox) in enumerate(database_content['faces']):
                    content = f"""
                    Face Registration Record:
                    - Face ID: {face_id}
                    - Person Name: {name}
                    - Registration Date: {reg_timestamp}
                    - Registration Time: {reg_timestamp.strftime('%Y-%m-%d %H:%M:%S') if reg_timestamp else 'Unknown'}
                    - Quality Score: {quality_score}
                    - Registration Order: {i + 1} (This is the {self.ordinal(i + 1)} registered person)
                    - Face Bounding Box: {face_bbox}
                    
                    Summary: {name} was registered as the {self.ordinal(i + 1)} person in the face recognition system on {reg_timestamp.strftime('%B %d, %Y at %H:%M:%S') if reg_timestamp else 'unknown date'} with a quality score of {quality_score}.
                    """
                    
                    documents.append(Document(
                        page_content=content,
                        metadata={
                            'type': 'face_registration',
                            'face_id': face_id,
                            'person_name': name,
                            'registration_timestamp': str(reg_timestamp),
                            'registration_order': i + 1,
                            'quality_score': quality_score
                        }
                    ))
            
            # Create documents for recognition logs
            if 'recognition_logs' in database_content:
                for log_id, person_name, confidence, similarity_score, rec_timestamp, status, face_quality in database_content['recognition_logs']:
                    content = f"""
                    Face Recognition Log:
                    - Log ID: {log_id}
                    - Recognized Person: {person_name}
                    - Recognition Confidence: {confidence}%
                    - Similarity Score: {similarity_score}
                    - Recognition Time: {rec_timestamp.strftime('%Y-%m-%d %H:%M:%S') if rec_timestamp else 'Unknown'}
                    - Recognition Status: {status}
                    - Face Quality: {face_quality}
                    
                    Summary: {person_name} was recognized on {rec_timestamp.strftime('%B %d, %Y at %H:%M:%S') if rec_timestamp else 'unknown date'} with {confidence}% confidence and {status} status.
                    """
                    
                    documents.append(Document(
                        page_content=content,
                        metadata={
                            'type': 'recognition_log',
                            'log_id': log_id,
                            'person_name': person_name,
                            'confidence': confidence,
                            'recognition_timestamp': str(rec_timestamp),
                            'status': status
                        }
                    ))
            
            # Create document for overall statistics
            if 'statistics' in database_content:
                stats = database_content['statistics']
                content = f"""
                Face Recognition System Statistics:
                - Total Registered Faces: {stats['total_faces']}
                - Total Unique People: {stats['unique_people']}
                - Successful Recognitions: {stats['successful_recognitions']}
                - Success Rate: {(stats['successful_recognitions'] / max(stats['total_faces'], 1)) * 100:.2f}%
                
                Summary: The face recognition system currently has {stats['total_faces']} registered faces representing {stats['unique_people']} unique people, with {stats['successful_recognitions']} successful recognitions recorded.
                """
                
                documents.append(Document(
                    page_content=content,
                    metadata={
                        'type': 'system_statistics',
                        'total_faces': stats['total_faces'],
                        'unique_people': stats['unique_people'],
                        'successful_recognitions': stats['successful_recognitions']
                    }
                ))
            
            logger.info(f"Created {len(documents)} documents from database content")
            return documents
            
        except Exception as e:
            logger.error(f"Error creating documents: {e}")
            return []
    
    def ordinal(self, n: int) -> str:
        """Convert number to ordinal (1st, 2nd, 3rd, etc.)"""
        if 10 <= n % 100 <= 20:
            suffix = 'th'
        else:
            suffix = {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')
        return f"{n}{suffix}"
    
    def setup_rag_system(self):
        """Setup the RAG system with vector store and chains"""
        try:
            # Fetch database content
            database_content = self.fetch_database_content()
            if not database_content:
                logger.warning("No database content found")
                return
            
            # Create documents
            documents = self.create_documents_from_data(database_content)
            if not documents:
                logger.warning("No documents created")
                return
            
            # Split documents
            text_splitter = CharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                separator="\n"
            )
            split_docs = text_splitter.split_documents(documents)
            
            # Create vector store
            self.vectorstore = FAISS.from_documents(
                split_docs,
                self.embeddings
            )
            
            # Create custom prompt template
            custom_prompt = PromptTemplate(
                template="""You are an AI assistant for a face recognition system database. 
                Use the following context to answer questions about registered people, registration dates, recognition logs, and system statistics.

                Be specific with names, dates, and numbers. When asked about ordinal positions (1st, 2nd, 3rd, etc.), 
                provide the exact person's name and registration details.

                Context: {context}

                Question: {question}

                Answer: Provide a clear, specific answer based on the database information. If asking about specific positions 
                (like "3rd registered person"), include the person's name, registration date, and any other relevant details.""",
                input_variables=["context", "question"]
            )
            
            # Create QA chain
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=OpenAI(temperature=0.1, max_tokens=500),
                chain_type="stuff",
                retriever=self.vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 5}
                ),
                chain_type_kwargs={"prompt": custom_prompt},
                return_source_documents=True
            )
            
            logger.info("✅ RAG system setup completed successfully")
            
        except Exception as e:
            logger.error(f"❌ Error setting up RAG system: {e}")
    
    def refresh_database_content(self):
        """Refresh the vector store with latest database content"""
        try:
            logger.info("Refreshing database content...")
            self.setup_rag_system()
            logger.info("✅ Database content refreshed")
            return True
        except Exception as e:
            logger.error(f"❌ Error refreshing database content: {e}")
            return False
    
    def query(self, question: str, use_conversation: bool = True) -> Dict[str, Any]:
        """Query the RAG system"""
        try:
            if not self.vectorstore:
                return {
                    'answer': 'RAG system not initialized. Please check database connection and OpenAI API key.',
                    'source_documents': [],
                    'error': 'System not initialized'
                }
            
            # Use invoke instead of deprecated __call__ method
            result = self.qa_chain.invoke({"query": question})
            
            # Convert source documents to serializable format
            source_docs = []
            if 'source_documents' in result:
                for doc in result['source_documents']:
                    source_docs.append({
                        'content': doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                        'metadata': doc.metadata
                    })
            
            return {
                'answer': result['result'],
                'source_documents': source_docs
            }
            
        except Exception as e:
            logger.error(f"Error querying RAG system: {e}")
            return {
                'answer': f'Error processing query: {str(e)}',
                'source_documents': [],
                'error': str(e)
            }

class FaceRecognitionSystem:
    def __init__(self):
        """Initialize the face recognition system"""
        # Database configuration - Fixed connection parameters
        self.db_config = {
            'host': 'localhost',
            'user': 'root',
            'password': 'sara',
            'database': 'facial_recognize',
            'autocommit': True,
            'auth_plugin': 'mysql_native_password'
        }
        
        # Initialize InsightFace model with error handling
        try:
            self.app = insightface.app.FaceAnalysis(providers=['CPUExecutionProvider'])
            self.app.prepare(ctx_id=0, det_size=(640, 640))
            logger.info("✅ InsightFace model loaded successfully")
        except Exception as e:
            logger.error(f"❌ Error loading InsightFace model: {e}")
            self.app = None
        
        # Face recognition threshold
        self.similarity_threshold = 0.4
        
        # Initialize database
        self.init_database()
    
    def test_db_connection(self):
        """Test database connection"""
        try:
            connection = mysql.connector.connect(**self.db_config)
            connection.ping(reconnect=True)
            connection.close()
            return True
        except mysql.connector.Error as e:
            logger.error(f"Database connection test failed: {e}")
            return False
        
    def get_db_connection(self):
        """Get database connection with retry logic"""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                connection = mysql.connector.connect(**self.db_config)
                connection.ping(reconnect=True)
                return connection
            except mysql.connector.Error as e:
                logger.error(f"Database connection attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    return None
        return None
    
    def init_database(self):
        """Initialize database tables - FIXED table structure"""
        try:
            connection = self.get_db_connection()
            if not connection:
                logger.error("❌ Cannot initialize database - no connection")
                return
            
            cursor = connection.cursor()
            
            # Create database if it doesn't exist
            cursor.execute("CREATE DATABASE IF NOT EXISTS facial_recognize")
            cursor.execute("USE facial_recognize")
            
            # FIXED: Create registered_faces table with correct column names
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS registered_faces (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    face_encoding LONGTEXT NOT NULL,
                    registration_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    quality_score FLOAT,
                    face_bbox VARCHAR(255)
                )
            ''')
            
            # Create recognition log table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS recognition_log (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    person_name VARCHAR(255),
                    confidence FLOAT,
                    similarity_score FLOAT,
                    recognition_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    status VARCHAR(50),
                    face_quality FLOAT
                )
            ''')
            
            connection.commit()
            connection.close()
            logger.info("✅ Database initialized successfully")
            
        except Exception as e:
            logger.error(f"❌ Error initializing database: {e}")
    
    def extract_face_encoding(self, image_array):
        """Extract face encoding from image"""
        try:
            if self.app is None:
                logger.error("InsightFace model not loaded")
                return None, None, None
                
            faces = self.app.get(image_array)
            if len(faces) == 0:
                return None, None, None
            
            # Get the largest face (most prominent)
            face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            
            # Calculate face quality based on size and detection confidence
            face_area = (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])
            quality_score = min(1.0, face_area / (100 * 100))  # Normalize by 100x100 pixels
            
            return face.embedding, face.bbox, quality_score
            
        except Exception as e:
            logger.error(f"Error extracting face encoding: {e}")
            return None, None, None
    
    def draw_face_box(self, image_array, bbox, name="", confidence=0):
        """Draw bounding box around detected face with improved visual presentation"""
        try:
            # Convert bbox to integers
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            
            # Draw rectangle with thicker border
            cv2.rectangle(image_array, (x1, y1), (x2, y2), (0, 255, 0), 3)
            
            # Calculate label text
            if name:
                label = f"{name} ({confidence:.1f}% confidence)" if confidence > 0 else name
                
                # Calculate text size and position
                text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
                text_x = x1
                text_y = y1 - 10
                
                # Draw background for text
                cv2.rectangle(
                    image_array,
                    (text_x, text_y - text_size[1] - 10),
                    (text_x + text_size[0] + 20, text_y + 10),
                    (0, 255, 0),
                    -1
                )
                
                # Draw the text
                cv2.putText(
                    image_array,
                    label,
                    (text_x + 10, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA
                )
            
            return image_array
        except Exception as e:
            logger.error(f"Error drawing face box: {e}")
            return image_array
    
    def register_face(self, name: str, image_data: str):
        """Register a new face"""
        try:
            if not name or not image_data:
                return {'success': False, 'message': 'Name and image are required'}
            
            # Decode base64 image
            try:
                image_bytes = base64.b64decode(image_data.split(',')[1])
                image_array = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            except Exception as e:
                logger.error(f"Error decoding image: {e}")
                return {'success': False, 'message': 'Invalid image format'}
            
            # Extract face encoding
            face_encoding, face_bbox, quality_score = self.extract_face_encoding(image_array)
            
            if face_encoding is None:
                return {'success': False, 'message': 'No face detected in the image'}
            
            # Draw bounding box on image
            if face_bbox is not None:
                image_with_box = self.draw_face_box(image_array.copy(), face_bbox, name)
                _, buffer = cv2.imencode('.jpg', image_with_box)
                processed_image = base64.b64encode(buffer).decode('utf-8')
            else:
                processed_image = None
            
            # Convert encoding to string for storage
            encoding_str = json.dumps(face_encoding.tolist())
            bbox_str = json.dumps(face_bbox.tolist()) if face_bbox is not None else None
            
            # FIXED: Store in registered_faces table
            connection = self.get_db_connection()
            if not connection:
                return {'success': False, 'message': 'Database connection failed'}
            
            cursor = connection.cursor()
            cursor.execute('''
                INSERT INTO registered_faces (name, face_encoding, quality_score, face_bbox)
                VALUES (%s, %s, %s, %s)
            ''', (name, encoding_str, quality_score, bbox_str))
            
            connection.commit()
            face_id = cursor.lastrowid
            connection.close()
            
            logger.info(f"✅ Face registered: {name} (ID: {face_id})")
            return {
                'success': True, 
                'message': f'Face registered successfully for {name}',
                'face_id': face_id,
                'quality_score': quality_score,
                'processed_image': processed_image,
                'bbox': face_bbox.tolist() if face_bbox is not None else None
            }
            
        except Exception as e:
            logger.error(f"❌ Error registering face: {e}")
            return {'success': False, 'message': f'Registration failed: {str(e)}'}
    
    def recognize_face(self, image_data: str):
        """Recognize multiple faces from image"""
        try:
            if not image_data:
                return {'success': False, 'message': 'Image is required'}
            
            # Decode base64 image
            try:
                image_bytes = base64.b64decode(image_data.split(',')[1])
                image_array = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            except Exception as e:
                logger.error(f"Error decoding image: {e}")
                return {'success': False, 'message': 'Invalid image format'}
            
            # Get all registered faces from database
            connection = self.get_db_connection()
            if not connection:
                return {'success': False, 'message': 'Database connection failed'}
            
            cursor = connection.cursor()
            cursor.execute('SELECT id, name, face_encoding FROM registered_faces')
            registered_faces = cursor.fetchall()
            
            if not registered_faces:
                connection.close()
                return {'success': False, 'message': 'No registered faces found'}
            
            # Process all detected faces
            faces = self.app.get(image_array)
            if len(faces) == 0:
                return {'success': False, 'message': 'No faces detected in the image'}
            
            # Initialize processed image
            processed_image = image_array.copy()
            recognized_faces = []
            
            for face in faces:
                # Get face encoding and quality
                face_encoding = face.embedding
                face_bbox = face.bbox
                quality_score = min(1.0, (face_bbox[2] - face_bbox[0]) * (face_bbox[3] - face_bbox[1]) / (100 * 100))
                
                # Find best match for this face
                best_match = None
                best_similarity = 0
                
                for face_id, name, encoding_str in registered_faces:
                    try:
                        stored_encoding = np.array(json.loads(encoding_str))
                        similarity = cosine_similarity([face_encoding], [stored_encoding])[0][0]
                        
                        if similarity > best_similarity and similarity > self.similarity_threshold:
                            best_similarity = similarity
                            best_match = {'id': face_id, 'name': name, 'similarity': similarity}
                    except Exception as e:
                        logger.error(f"Error comparing encodings: {e}")
                        continue
                
                # Draw bounding box
                if best_match:
                    person_name = best_match['name']
                    confidence = best_similarity * 100
                    status = "SUCCESS"
                    processed_image = self.draw_face_box(processed_image, face_bbox, person_name, confidence)
                    
                    # Log recognition
                    cursor.execute('''
                        INSERT INTO recognition_log (person_name, confidence, similarity_score, status, face_quality)
                        VALUES (%s, %s, %s, %s, %s)
                    ''', (person_name, confidence, best_similarity, status, quality_score))
                    
                    recognized_faces.append({
                        'success': True,
                        'person_name': person_name,
                        'confidence': confidence,
                        'similarity_score': best_similarity,
                        'face_id': best_match['id'],
                        'bbox': face_bbox.tolist()
                    })
                    
                    logger.info(f"✅ Face recognized: {person_name} ({confidence:.2f}% confidence)")
                else:
                    processed_image = self.draw_face_box(processed_image, face_bbox, "Unknown", 0)
                    
                    # Log unknown face
                    cursor.execute('''
                        INSERT INTO recognition_log (person_name, confidence, similarity_score, status, face_quality)
                        VALUES (%s, %s, %s, %s, %s)
                    ''', ("Unknown", 0, 0, "UNKNOWN", quality_score))
                    
                    recognized_faces.append({
                        'success': False,
                        'message': 'Face not recognized',
                        'confidence': 0,
                        'bbox': face_bbox.tolist()
                    })
            
            # Encode processed image
            _, buffer = cv2.imencode('.jpg', processed_image)
            processed_image_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Commit database changes
            connection.commit()
            connection.close()
            
            return {
                'success': True,
                'faces': recognized_faces,
                'processed_image': processed_image_base64,
                'total_faces': len(faces)
            }
            
        except Exception as e:
            logger.error(f"❌ Error recognizing faces: {e}")
            return {'success': False, 'message': f'Recognition failed: {str(e)}'}
    
    def get_registered_faces(self):
        """Get all registered faces - FIXED table name"""
        try:
            connection = self.get_db_connection()
            if not connection:
                return []
            
            cursor = connection.cursor()
            cursor.execute('''
                SELECT id, name, registration_timestamp, quality_score 
                FROM registered_faces 
                ORDER BY registration_timestamp DESC
            ''')
            faces = cursor.fetchall()
            connection.close()
            
            return [
                {
                    'id': face_id,
                    'name': name,
                    'registration_date': timestamp.strftime('%Y-%m-%d %H:%M:%S') if timestamp else None,
                    'quality_score': quality_score
                }
                for face_id, name, timestamp, quality_score in faces
            ]
            
        except Exception as e:
            logger.error(f"Error getting registered faces: {e}")
            return []

# Global instances
face_system = FaceRecognitionSystem()
rag_system = None

def initialize_rag_system(openai_api_key: str):
    """Initialize the global RAG system"""
    global rag_system
    try:
        rag_system = FaceRecognitionRAG(openai_api_key)
        logger.info("✅ RAG system initialized successfully")
        return True
    except Exception as e:
        logger.error(f"❌ Failed to initialize RAG system: {e}")
        return False

# Modern UI Template with Updated Design
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🎯 Real-time Face Recognition System</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            color: #333;
        }

        .container {
            display: flex;
            height: 100vh;
        }

        /* Main Content Area */
        .main-content {
            flex: 1;
            display: flex;
            flex-direction: column;
            padding: 20px;
        }

        .header {
            text-align: center;
            margin-bottom: 20px;
            color: white;
        }

        .header h1 {
            font-size: 2.2rem;
            margin-bottom: 5px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }

        .header p {
            font-size: 1rem;
            opacity: 0.9;
        }

        /* Video Section */
        .video-section {
            flex: 1;
            background: white;
            border-radius: 15px;
            padding: 20px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            display: flex;
            flex-direction: column;
        }

        .video-container {
            position: relative;
            flex: 1;
            background: #f0f0f0;
            border-radius: 10px;
            overflow: hidden;
            border: 2px solid #ddd;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        #video {
            width: 100%;
            height: 100%;
            object-fit: cover;
        }

        .processed-image {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: none;
        }

        .video-overlay {
            position: absolute;
            top: 10px;
            left: 10px;
            background: rgba(0,0,0,0.8);
            color: white;
            padding: 8px 12px;
            border-radius: 5px;
            font-size: 0.9rem;
            max-width: calc(100% - 20px);
            word-wrap: break-word;
        }

        .recognition-results {
            position: absolute;
            bottom: 10px;
            left: 10px;
            right: 10px;
            background: rgba(0,0,0,0.8);
            color: white;
            padding: 10px;
            border-radius: 5px;
            font-size: 0.8rem;
            display: none;
        }

        .face-result {
            margin-bottom: 5px;
            padding: 3px 0;
            border-bottom: 1px solid rgba(255,255,255,0.3);
        }

        .face-result:last-child {
            border-bottom: none;
            margin-bottom: 0;
        }

        .face-recognized {
            color: #4CAF50;
        }

        .face-unknown {
            color: #FF6B6B;
        }

        .controls {
            margin-top: 15px;
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            justify-content: center;
        }

        .btn {
            padding: 12px 20px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-weight: 600;
            transition: all 0.3s ease;
            font-size: 0.9rem;
        }

        .btn-primary {
            background: linear-gradient(45deg, #667eea, #764ba2);
            color: white;
        }

        .btn-success {
            background: linear-gradient(45deg, #56ab2f, #a8e6cf);
            color: white;
        }

        .btn-danger {
            background: linear-gradient(45deg, #ff6b6b, #ee5a52);
            color: white;
        }

        .btn-info {
            background: linear-gradient(45deg, #74b9ff, #0984e3);
            color: white;
        }

        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }

        .btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }

        /* Sidebar */
        .sidebar {
            width: 350px;
            background: rgba(255,255,255,0.95);
            backdrop-filter: blur(10px);
            padding: 20px;
            overflow-y: auto;
            box-shadow: -5px 0 15px rgba(0,0,0,0.1);
        }

        .sidebar h3 {
            color: #333;
            margin-bottom: 15px;
            font-size: 1.3rem;
            border-bottom: 2px solid #667eea;
            padding-bottom: 8px;
        }

        .form-group {
            margin-bottom: 20px;
        }

        .form-group label {
            display: block;
            margin-bottom: 8px;
            font-weight: 600;
            color: #555;
        }

        .form-control {
            width: 100%;
            padding: 12px;
            border: 2px solid #ddd;
            border-radius: 8px;
            font-size: 0.9rem;
            transition: border-color 0.3s ease;
        }

        .form-control:focus {
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }

        .file-input-wrapper {
            position: relative;
            overflow: hidden;
            display: inline-block;
            width: 100%;
        }

        .file-input {
            position: absolute;
            left: -9999px;
        }

        .file-input-label {
            display: block;
            padding: 12px;
            background: #f8f9fa;
            border: 2px dashed #ddd;
            border-radius: 8px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s ease;
            color: #666;
        }

        .file-input-label:hover {
            background: #e9ecef;
            border-color: #667eea;
        }

        .chat-section {
            margin-top: 30px;
        }

        .chat-container {
            height: 300px;
            border: 2px solid #ddd;
            border-radius: 8px;
            overflow-y: auto;
            padding: 15px;
            background: white;
            margin-bottom: 15px;
        }

        .chat-message {
            margin-bottom: 15px;
            padding: 10px;
            border-radius: 8px;
        }

        .chat-message.user {
            background: #667eea;
            color: white;
            margin-left: 20px;
        }

        .chat-message.bot {
            background: #f8f9fa;
            color: #333;
            margin-right: 20px;
        }

        .chat-input-group {
            display: flex;
            gap: 10px;
        }

        .chat-input {
            flex: 1;
        }

        .status-section {
            margin-top: 20px;
            padding: 15px;
            background: rgba(255,255,255,0.9);
            border-radius: 8px;
        }

        .status-item {
            display: flex;
            justify-content: space-between;
            margin-bottom: 8px;
            padding: 5px 0;
            border-bottom: 1px solid #eee;
        }

        .status-item:last-child {
            border-bottom: none;
            margin-bottom: 0;
        }

        .status-label {
            font-weight: 600;
            color: #555;
        }

        .status-value {
            color: #667eea;
            font-weight: 500;
        }

        /* Responsive Design */
        @media (max-width: 768px) {
            .container {
                flex-direction: column;
            }
            
            .sidebar {
                width: 100%;
                order: 2;
            }
            
            .main-content {
                order: 1;
            }
            
            .controls {
                justify-content: center;
            }
        }

        /* Loading Spinner */
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 30px;
            height: 30px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .alert {
            padding: 12px;
            border-radius: 8px;
            margin-bottom: 15px;
            font-weight: 500;
        }

        .alert-success {
            background: #d4edda;
            color: #155724;
            border: 1px solid #c3e6cb;
        }

        .alert-danger {
            background: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }

        .alert-info {
            background: #cce7ff;
            color: #004085;
            border: 1px solid #b8daff;
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- Main Content -->
        <div class="main-content">
            <div class="header">
                <h1>🎯 Real-time Face Recognition System</h1>
                <p>Advanced AI-Powered Face Detection & Recognition</p>
            </div>

            <div class="video-section">
                <div class="video-container">
                    <video id="video" autoplay muted playsinline></video>
                    <img id="processedImage" class="processed-image" alt="Processed">
                    <div class="video-overlay" id="videoOverlay">Ready</div>
                    <div class="recognition-results" id="recognitionResults"></div>
                </div>

                <div class="controls">
                    <button class="btn btn-primary" onclick="startCamera()">📹 Start Camera</button>
                    <button class="btn btn-danger" onclick="stopCamera()">⏹️ Stop Camera</button>
                    <button class="btn btn-success" onclick="captureAndRecognize()">🔍 Recognize Face</button>
                    <button class="btn btn-info" onclick="refreshData()">🔄 Refresh Data</button>
                </div>
            </div>
        </div>

        <!-- Sidebar -->
        <div class="sidebar">
            <!-- Registration Section -->
            <h3>👤 Register New Face</h3>
            <div class="form-group">
                <label for="personName">Person Name:</label>
                <input type="text" id="personName" class="form-control" placeholder="Enter person's name">
            </div>
            <div class="form-group">
                <label>Photo:</label>
                <div class="file-input-wrapper">
                    <input type="file" id="photoInput" class="file-input" accept="image/*">
                    <label for="photoInput" class="file-input-label">
                        📷 Choose Photo or Use Camera
                    </label>
                </div>
            </div>
            <button class="btn btn-success" onclick="registerFace()" style="width: 100%;">
                ✅ Register Face
            </button>

            <!-- Status Section -->
            <div class="status-section">
                <h3>📊 System Status</h3>
                <div class="status-item">
                    <span class="status-label">Camera Status:</span>
                    <span class="status-value" id="cameraStatus">Stopped</span>
                </div>
                <div class="status-item">
                    <span class="status-label">Registered Faces:</span>
                    <span class="status-value" id="registeredCount">0</span>
                </div>
                <div class="status-item">
                    <span class="status-label">Last Recognition:</span>
                    <span class="status-value" id="lastRecognition">None</span>
                </div>
            </div>

            <!-- Chat Section -->
            <div class="chat-section">
                <h3>💬 Ask Questions</h3>
                <div class="chat-container" id="chatContainer">
                    <div class="chat-message bot">
                        Hi! I can help you with questions about registered faces, recognition logs, and system statistics. Try asking:
                        <br>• "Who was the 3rd person registered?"
                        <br>• "How many people are registered?"
                        <br>• "Show me recent recognition logs"
                    </div>
                </div>
                <div class="chat-input-group">
                    <input type="text" id="chatInput" class="form-control chat-input" 
                           placeholder="Ask about the face recognition database...">
                    <button class="btn btn-primary" onclick="sendChatMessage()">Send</button>
                </div>
            </div>
        </div>
    </div>

    <script>
        let video = document.getElementById('video');
        let processedImage = document.getElementById('processedImage');
        let videoOverlay = document.getElementById('videoOverlay');
        let recognitionResults = document.getElementById('recognitionResults');
        let stream = null;
        let isRecognizing = false;

        // Initialize on page load
        document.addEventListener('DOMContentLoaded', function() {
            refreshData();
            
            // Auto-start camera
            setTimeout(startCamera, 1000);
            
            // Enable Enter key for chat
            document.getElementById('chatInput').addEventListener('keypress', function(e) {
                if (e.key === 'Enter') {
                    sendChatMessage();
                }
            });
        });

        async function startCamera() {
            try {
                stream = await navigator.mediaDevices.getUserMedia({ 
                    video: { 
                        width: { ideal: 1280 },
                        height: { ideal: 720 }
                    } 
                });
                video.srcObject = stream;
                video.style.display = 'block';
                processedImage.style.display = 'none';
                
                updateVideoOverlay('Camera Active');
                updateCameraStatus('Active');
                
                // Start continuous recognition
                startContinuousRecognition();
                
            } catch (err) {
                console.error('Error accessing camera:', err);
                updateVideoOverlay('Camera Error');
                updateCameraStatus('Error');
                alert('Error accessing camera: ' + err.message);
            }
        }

        function stopCamera() {
            if (stream) {
                stream.getTracks().forEach(track => track.stop());
                stream = null;
            }
            video.srcObject = null;
            video.style.display = 'none';
            processedImage.style.display = 'none';
            recognitionResults.style.display = 'none';
            
            updateVideoOverlay('Camera Stopped');
            updateCameraStatus('Stopped');
            isRecognizing = false;
        }

        function startContinuousRecognition() {
            if (!stream || isRecognizing) return;
            
            isRecognizing = true;
            const recognizeInterval = setInterval(() => {
                if (!stream || !isRecognizing) {
                    clearInterval(recognizeInterval);
                    return;
                }
                captureAndRecognize(false); // Silent recognition
            }, 3000); // Recognize every 3 seconds
        }

        async function captureAndRecognize(showAlert = true) {
            if (!stream) {
                if (showAlert) alert('Please start the camera first');
                return;
            }

            try {
                // Capture frame from video
                const canvas = document.createElement('canvas');
                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(video, 0, 0);
                
                // Convert to base64
                const imageData = canvas.toDataURL('image/jpeg', 0.8);
                
                // Send for recognition
                const response = await fetch('/recognize', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ image: imageData })
                });

                const result = await response.json();
                
                if (result.success && result.faces && result.faces.length > 0) {
                    // Process multiple faces
                    displayMultipleFaceResults(result.faces);
                    
                    // Update overlay with total faces detected
                    updateVideoOverlay(`${result.total_faces} face(s) detected`);
                    
                    // Update last recognition with recognized faces
                    const recognizedFaces = result.faces.filter(f => f.success);
                    if (recognizedFaces.length > 0) {
                        const names = recognizedFaces.map(f => f.person_name).join(', ');
                        updateLastRecognition(names);
                    }
                    
                    // Show processed image with bounding boxes
                    if (result.processed_image) {
                        processedImage.src = 'data:image/jpeg;base64,' + result.processed_image;
                        processedImage.style.display = 'block';
                        video.style.display = 'none';
                        
                        // Switch back to video after 4 seconds
                        setTimeout(() => {
                            if (stream) {
                                video.style.display = 'block';
                                processedImage.style.display = 'none';
                            }
                        }, 4000);
                    }
                    
                    if (showAlert && recognizedFaces.length > 0) {
                        const names = recognizedFaces.map(f => f.person_name).join(', ');
                        alert(`Recognized: ${names}`);
                    }
                } else {
                    updateVideoOverlay('No faces detected');
                    recognitionResults.style.display = 'none';
                    if (showAlert && result.message) {
                        alert('Face recognition: ' + result.message);
                    }
                }
            } catch (error) {
                console.error('Error in captureAndRecognize:', error);
                updateVideoOverlay('Error: ' + error.message);
                recognitionResults.style.display = 'none';
                if (showAlert) {
                    alert('Error during face recognition: ' + error.message);
                }
            }
        }

        function displayMultipleFaceResults(faces) {
            if (!faces || faces.length === 0) {
                recognitionResults.style.display = 'none';
                return;
            }

            let resultsHTML = '';
            faces.forEach((face, index) => {
                if (face.success) {
                    resultsHTML += `
                        <div class="face-result face-recognized">
                            👤 Face ${index + 1}: ${face.person_name} (${face.confidence.toFixed(1)}%)
                        </div>
                    `;
                } else {
                    resultsHTML += `
                        <div class="face-result face-unknown">
                            ❓ Face ${index + 1}: Unknown
                        </div>
                    `;
                }
            });

            recognitionResults.innerHTML = resultsHTML;
            recognitionResults.style.display = 'block';

            // Hide results after 5 seconds
            setTimeout(() => {
                recognitionResults.style.display = 'none';
            }, 5000);
        }

        async function registerFace() {
            const name = document.getElementById('personName').value.trim();
            const photoInput = document.getElementById('photoInput');
            
            if (!name) {
                alert('Please enter a person name');
                return;
            }

            let imageData = null;

            // Check if photo is uploaded
            if (photoInput.files && photoInput.files[0]) {
                const file = photoInput.files[0];
                imageData = await fileToBase64(file);
            } else if (stream) {
                // Capture from camera
                const canvas = document.createElement('canvas');
                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(video, 0, 0);
                imageData = canvas.toDataURL('image/jpeg', 0.8);
            } else {
                alert('Please upload a photo or start the camera');
                return;
            }

            try {
                const response = await fetch('/register', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({
                        name: name,
                        image: imageData
                    })
                });

                const result = await response.json();
                
                if (result.success) {
                    showNotification(`Face registered successfully for ${name}!`, 'success');
                    
                    // Clear form
                    document.getElementById('personName').value = '';
                    document.getElementById('photoInput').value = '';
                    
                    // Show processed image if available
                    if (result.processed_image) {
                        processedImage.src = 'data:image/jpeg;base64,' + result.processed_image;
                        processedImage.style.display = 'block';
                        video.style.display = 'none';
                        
                        setTimeout(() => {
                            if (stream) {
                                video.style.display = 'block';
                                processedImage.style.display = 'none';
                            }
                        }, 5000);
                    }
                    
                    // Refresh data
                    refreshData();
                } else {
                    showNotification(result.message || 'Registration failed', 'danger');
                }
                
            } catch (error) {
                console.error('Registration error:', error);
                showNotification('Registration failed: ' + error.message, 'danger');
            }
        }

        async function sendChatMessage() {
            const chatInput = document.getElementById('chatInput');
            const message = chatInput.value.trim();
            
            if (!message) return;
            
            // Add user message to chat
            addChatMessage(message, 'user');
            chatInput.value = '';
            
            // Show loading
            const loadingId = addChatMessage('Thinking...', 'bot');
            
            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ question: message })
                });
                
                const result = await response.json();
                
                // Remove loading message
                const loadingElement = document.getElementById(loadingId);
                if (loadingElement) {
                    loadingElement.remove();
                }
                
                // Add bot response
                addChatMessage(result.answer || 'Sorry, I could not process your question.', 'bot');
                
            } catch (error) {
                console.error('Chat error:', error);
                const loadingElement = document.getElementById(loadingId);
                if (loadingElement) {
                    loadingElement.remove();
                }
                addChatMessage('Sorry, there was an error processing your question.', 'bot');
            }
        }

        function addChatMessage(message, sender) {
            const chatContainer = document.getElementById('chatContainer');
            const messageDiv = document.createElement('div');
            const messageId = 'msg_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);
            
            messageDiv.id = messageId;
            messageDiv.className = `chat-message ${sender}`;
            messageDiv.textContent = message;
            
            chatContainer.appendChild(messageDiv);
            chatContainer.scrollTop = chatContainer.scrollHeight;
            
            return messageId;
        }

        async function refreshData() {
            try {
                const response = await fetch('/status');
                if (response.ok) {
                    const data = await response.json();
                    const registeredCountElement = document.getElementById('registeredCount');
                    if (registeredCountElement) {
                        registeredCountElement.textContent = data.registered_faces || 0;
                    }
                }
            } catch (error) {
                console.error('Error refreshing data:', error);
            }
        }

        function updateVideoOverlay(text) {
            if (videoOverlay) {
                videoOverlay.textContent = text;
            }
        }

        function updateCameraStatus(status) {
            const cameraStatusElement = document.getElementById('cameraStatus');
            if (cameraStatusElement) {
                cameraStatusElement.textContent = status;
            }
        }

        function updateLastRecognition(name) {
            const now = new Date().toLocaleTimeString();
            const lastRecognitionElement = document.getElementById('lastRecognition');
            if (lastRecognitionElement) {
                lastRecognitionElement.textContent = `${name} at ${now}`;
            }
        }

        function showNotification(message, type) {
            // Create notification element
            const notification = document.createElement('div');
            notification.className = `alert alert-${type}`;
            notification.textContent = message;
            notification.style.position = 'fixed';
            notification.style.top = '20px';
            notification.style.right = '20px';
            notification.style.zIndex = '9999';
            notification.style.maxWidth = '300px';
            
            document.body.appendChild(notification);
            
            // Remove after 3 seconds
            setTimeout(() => {
                if (notification.parentNode) {
                    notification.parentNode.removeChild(notification);
                }
            }, 3000);
        }

        
        function fileToBase64(file) {
            return new Promise((resolve, reject) => {
                const reader = new FileReader();
                reader.readAsDataURL(file);
                reader.onload = () => resolve(reader.result);
                reader.onerror = error => reject(error);
            });
        }
    </script>
</body>
</html>
"""

# Flask Routes
@app.route('/')
def index():
    """Main page"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/register', methods=['POST'])
def register():
    """Register a new face"""
    try:
        data = request.get_json()
        name = data.get('name')
        image = data.get('image')
        
        result = face_system.register_face(name, image)
        
        # Refresh RAG system after new registration
        if result.get('success') and rag_system:
            rag_system.refresh_database_content()
        
        return jsonify(result)
    except Exception as e:
        logger.error(f"Registration endpoint error: {e}")
        return jsonify({'success': False, 'message': str(e)})

@app.route('/recognize', methods=['POST'])
def recognize():
    """Recognize a face"""
    try:
        data = request.get_json()
        image = data.get('image')
        
        result = face_system.recognize_face(image)
        return jsonify(result)
    except Exception as e:
        logger.error(f"Recognition endpoint error: {e}")
        return jsonify({'success': False, 'message': str(e)})

@app.route('/chat', methods=['POST'])
def chat():
    """Chat with RAG system"""
    try:
        if not rag_system:
            return jsonify({
                'answer': 'RAG system not initialized. Please check your OpenAI API key and database connection.',
                'error': 'RAG system not available'
            })
        
        data = request.get_json()
        question = data.get('question', '')
        
        result = rag_system.query(question)
        return jsonify(result)
    except Exception as e:
        logger.error(f"Chat endpoint error: {e}")
        return jsonify({
            'answer': f'Error processing your question: {str(e)}',
            'error': str(e)
        })



@app.route('/refresh', methods=['POST'])
def refresh():
    """Refresh RAG system data"""
    try:
        if rag_system:
            success = rag_system.refresh_database_content()
            return jsonify({'success': success})
        else:
            return jsonify({'success': False, 'message': 'RAG system not initialized'})
    except Exception as e:
        logger.error(f"Refresh endpoint error: {e}")
        return jsonify({'success': False, 'message': str(e)})

if __name__ == '__main__':
    print("🚀 Starting Face Recognition System...")
    print("=" * 50)
    
    # Test database connection
    if face_system.test_db_connection():
        print("✅ Database connection: OK")
    else:
        print("❌ Database connection: FAILED")
        print("Please check your MySQL server and database configuration")
    
    # Initialize RAG system
    if initialize_rag_system(openai_api_key):
        print("✅ RAG system: OK")
    else:
        print("❌ RAG system: FAILED")
        print("Please check your OpenAI API key and database connection")
    
    print("=" * 50)
    print("🌐 Server starting on http://localhost:5000")
    print("📱 Open your browser and navigate to the URL above")
    print("=" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5000)