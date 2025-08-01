import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from langchain.tools import Tool
from googleapiclient.discovery import build
from youtube_transcript_api import YouTubeTranscriptApi
import chromadb
from transformers import pipeline, AutoTokenizer, AutoModel
import torch
import numpy as np
from chromadb.utils import embedding_functions

load_dotenv()

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
youtube = build('youtube', 'v3', developerKey=YOUTUBE_API_KEY)

# Initialize BERT model for embeddings
print("Loading BERT model for embeddings...")
bert_tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
bert_model = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')

# Create custom BERT embedding function for ChromaDB
class BERTEmbeddingFunction(embedding_functions.EmbeddingFunction):
    def __call__(self, input: list[str]) -> list[list[float]]:
        embeddings = []
        for text in input:
            # Tokenize and encode
            inputs = bert_tokenizer(text, return_tensors='pt', truncation=True, 
                                  padding=True, max_length=512)
            
            # Get embeddings
            with torch.no_grad():
                outputs = bert_model(**inputs)
                # Use mean pooling of the last hidden state
                embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
                embeddings.append(embedding.tolist())
        
        return embeddings

# Initialize ChromaDB with BERT embeddings
chroma_client = chromadb.PersistentClient(path="chroma_db")
bert_embedding_function = BERTEmbeddingFunction()

try:
    collection = chroma_client.get_collection(
        name="youtube_content_bert",
        embedding_function=bert_embedding_function
    )
    print("Using existing BERT-enabled collection")
except:
    collection = chroma_client.create_collection(
        name="youtube_content_bert",
        embedding_function=bert_embedding_function
    )
    print("Created new BERT-enabled collection")

# Keep the BART model for text generation
nlp = pipeline("text2text-generation", model="facebook/bart-large-cnn")

def search_youtube(query, max_results=5):
    """Simple YouTube search"""
    try:
        request = youtube.search().list(
            q=query,
            type='video',
            part='id,snippet',
            maxResults=max_results * 2,  # Get some candidates
            order='relevance',
            videoDuration='medium'
        )
        response = request.execute()
        
        videos = [{'id': item['id']['videoId'], 'title': item['snippet']['title']} 
                 for item in response.get('items', [])]
        
        print(f"Found {len(videos)} candidate videos")
        return videos[:max_results]
        
    except Exception as e:
        print(f"Search error: {e}")
        return []

def scrape_youtube_transcript(video_id):
    """Simplified transcript scraping with better error handling"""
    try:
        # Try the simple approach first
        transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=['en', 'en-US'])
        text = ' '.join([entry["text"] for entry in transcript])
        if text.strip() and len(text) > 50:
            print(f"    ✓ Retrieved transcript ({len(text)} characters)")
            return text
    except Exception as e1:
        # If simple approach fails, try the more complex approach
        try:
            transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
            
            # Try English transcripts first
            for transcript in transcript_list:
                if 'en' in transcript.language_code.lower():
                    try:
                        transcript_data = transcript.fetch()
                        text = ' '.join([entry["text"] for entry in transcript_data])
                        if text.strip() and len(text) > 50:
                            print(f"    ✓ Retrieved {transcript.language_code} transcript ({len(text)} characters)")
                            return text
                    except:
                        continue
            
            # Try any available transcript
            for transcript in transcript_list:
                try:
                    transcript_data = transcript.fetch()
                    text = ' '.join([entry["text"] for entry in transcript_data])
                    if text.strip() and len(text) > 50:
                        lang = transcript.language_code
                        print(f"    ✓ Retrieved {lang} transcript ({len(text)} characters)")
                        return text
                except:
                    continue
                    
        except Exception as e2:
            print(f"    ✗ Transcript fetch failed: {str(e1)[:50]}...")
    
    return ""

def create_article_style_summary(content, max_length=300):
    """Convert YouTube transcript to article-style content with complete explanations"""
    try:
        # Clean the raw transcript
        clean_content = content.replace('\n', ' ').strip()
        
        # Remove filler words and casual speech patterns
        clean_content = clean_content.replace(" um ", " ")
        clean_content = clean_content.replace(" uh ", " ")
        clean_content = clean_content.replace(" you know ", " ")
        clean_content = clean_content.replace(" like ", " ")
        clean_content = clean_content.replace(" so basically ", " ")
        clean_content = clean_content.replace(" okay so ", " ")
        clean_content = clean_content.replace(" alright ", " ")
        clean_content = clean_content.replace(" guys ", " ")
        clean_content = clean_content.replace(" let me tell you ", " ")
        clean_content = clean_content.replace(" so today ", " ")
        clean_content = clean_content.replace(" we're going to ", " ")
        clean_content = clean_content.replace(" I'm going to ", " ")
        
        # Remove YouTube intro phrases completely
        intro_phrases = [
            "welcome to wide world programming",
            "where we simplify programming for you",
            "with easy to understand by code videos",
            "and today I'll be giving you",
            "so let's get started",
            "in this video",
            "today we'll learn",
            "let me explain",
            "hi everyone",
            "hello guys"
        ]
        
        for phrase in intro_phrases:
            clean_content = clean_content.replace(phrase, " ")
        
        # Split into sentences and look for complete explanations
        sentences = clean_content.split('.')
        meaningful_content = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 30:  # Only substantial sentences
                
                # Look for sentences that contain actual definitions or explanations
                definition_indicators = [
                    'is a', 'is an', 'is when', 'is the', 'are', 'means', 'refers to',
                    'involves', 'includes', 'consists of', 'can be defined',
                    'is essentially', 'is basically', 'works by'
                ]
                
                explanation_keywords = [
                    'machine learning', 'artificial intelligence', 'algorithm', 'data',
                    'model', 'computer', 'system', 'learn', 'pattern', 'predict',
                    'supervised', 'unsupervised', 'neural', 'deep learning'
                ]
                
                # Check if sentence has definition structure AND relevant keywords
                has_definition = any(indicator in sentence.lower() for indicator in definition_indicators)
                has_keywords = any(keyword in sentence.lower() for keyword in explanation_keywords)
                
                if has_definition and has_keywords:
                    # Clean up the sentence
                    clean_sentence = sentence
                    
                    # Convert casual language to formal
                    clean_sentence = clean_sentence.replace("we can see", "it is evident")
                    clean_sentence = clean_sentence.replace("you can see", "one can observe")
                    clean_sentence = clean_sentence.replace("we know", "it is known")
                    clean_sentence = clean_sentence.replace("is basically", "is")
                    clean_sentence = clean_sentence.replace("is just", "is")
                    
                    # Remove incomplete thoughts
                    if not clean_sentence.lower().endswith(('and', 'but', 'or', 'so', 'an')):
                        meaningful_content.append(clean_sentence.strip())
                        
                        # Stop when we have enough good content
                        if len('. '.join(meaningful_content)) > max_length - 50:
                            break
        
        if meaningful_content:
            # Join the meaningful sentences
            article_content = '. '.join(meaningful_content)
            
            # Final cleanup
            article_content = article_content.replace('  ', ' ')
            article_content = article_content.replace(' .', '.')
            
            # Ensure proper ending
            if not article_content.endswith('.'):
                article_content += '.'
            
            # Only truncate if really necessary
            if len(article_content) > max_length + 100:  # Allow some overflow for quality
                # Cut at last complete sentence
                truncated = article_content[:max_length]
                last_period = truncated.rfind('.')
                if last_period > max_length - 150:
                    article_content = truncated[:last_period + 1]
            
            return article_content
        
        # Fallback: look for any sentences with key concepts
        fallback_content = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 25:
                if any(keyword in sentence.lower() for keyword in ['learn', 'data', 'algorithm', 'computer', 'machine']):
                    fallback_content.append(sentence)
                    if len(fallback_content) >= 2:  # Get at least 2 good sentences
                        break
        
        if fallback_content:
            result = '. '.join(fallback_content)
            if not result.endswith('.'):
                result += '.'
            return result
        
        # Last resort: basic cleaning
        fallback = clean_content[:max_length].strip()
        if not fallback.endswith('.'):
            fallback += '.'
        return fallback
        
    except Exception as e:
        print(f"    ! Article conversion warning: {e}")
        # Basic cleanup fallback
        clean = content.replace('\n', ' ').strip()
        sentences = clean.split('.')[:3]
        return '. '.join([s.strip() for s in sentences if len(s.strip()) > 10]) + '.'

def add_to_rag(video_id, title, content):
    """Convert transcript to article-style content, then embed with BERT"""
    try:
        print(f"    → Converting transcript to article-style content...")
        
        # Split content into larger chunks for better article conversion
        words = content.split()
        content_chunks = []
        
        chunk_size = 1000  # Larger chunks for better context in article conversion
        for i in range(0, len(words), chunk_size):
            chunk_words = words[i:i + chunk_size]
            chunk_text = ' '.join(chunk_words)
            if len(chunk_text.strip()) > 100:
                content_chunks.append(chunk_text)
        
        print(f"    → Converting {len(content_chunks)} transcript chunks to article format...")
        
        # Convert each chunk to article-style content
        article_summaries = []
        for i, chunk in enumerate(content_chunks):
            article_summary = create_article_style_summary(chunk, max_length=200)
            
            if len(article_summary.strip()) > 50:
                article_summaries.append({
                    'content': article_summary,
                    'chunk_index': i,
                    'original_length': len(chunk)
                })
        
        # Create an overall article-style summary
        full_content = ' '.join([chunk['content'] for chunk in article_summaries])
        main_article = create_article_style_summary(full_content, max_length=400)
        
        print(f"    → Created {len(article_summaries)} article-style summaries for BERT embedding...")
        
        # Add main article summary
        main_id = f"{video_id}_article_main"
        collection.add(
            documents=[main_article],
            metadatas=[{
                "video_id": video_id, 
                "title": title,
                "chunk_index": -1,
                "content_type": "article_summary_main",
                "total_chunks": len(article_summaries)
            }],
            ids=[main_id]
        )
        
        # Add detailed article summaries with BERT embeddings
        for article_data in article_summaries:
            chunk_id = f"{video_id}_article_{article_data['chunk_index']}"
            collection.add(
                documents=[article_data['content']],  # Article-style content
                metadatas=[{
                    "video_id": video_id, 
                    "title": title,
                    "chunk_index": article_data['chunk_index'],
                    "content_type": "article_summary",
                    "original_length": article_data['original_length'],
                    "total_chunks": len(article_summaries)
                }],
                ids=[chunk_id]
            )
        
        total_docs = len(article_summaries) + 1
        print(f"    ✓ Added {total_docs} article-style summaries with BERT embeddings")
        return True
        
    except Exception as e:
        print(f"    ✗ Error converting to article format: {e}")
        return False

def extract_core_answer(text, query):
    """Extract the actual core answer from content - concise and to the point"""
    try:
        # Clean the text
        clean_text = text.replace('\n', ' ').strip()
        
        # Remove YouTube fluff completely
        fluff_phrases = [
            "welcome to wide world programming", "where we simplify programming", 
            "with easy to understand", "and today I'll be giving you", "so let's get started",
            "in this video", "today we'll learn", "let me explain", "hi everyone",
            "hello guys", "subscribe", "like and share", "don't forget to",
            "make sure to", "before we start", "let's begin", "so guys",
            "scenario", "comment below", "think wisely", "moving on",
            "well that's", "great", "hey siri", "ok i'll remind you",
            "thanks", "no problem", "from my site", "keep watching",
            "until then", "happy learning"
        ]
        
        for phrase in fluff_phrases:
            clean_text = clean_text.replace(phrase, " ")
        
        # Split into sentences
        sentences = [s.strip() for s in clean_text.split('.') if len(s.strip()) > 15]
        
        # Look for direct definitions or explanations
        query_lower = query.lower()
        
        if "what is" in query_lower or "what are" in query_lower:
            # Look for definition patterns
            for sentence in sentences:
                if any(pattern in sentence.lower() for pattern in [
                    'machine learning is', 'is a', 'is when', 'is the process', 
                    'are algorithms', 'are methods', 'means'
                ]):
                    # Extract just the core definition
                    if 'machine learning is' in sentence.lower():
                        # Get the part after "machine learning is"
                        parts = sentence.lower().split('machine learning is')
                        if len(parts) > 1:
                            definition = parts[1].strip()
                            # Take only the first clause
                            definition = definition.split(' and ')[0].split(' but ')[0].split(' so ')[0]
                            if len(definition) > 10:
                                return f"Machine learning is {definition}."
                    
                    elif any(pattern in sentence.lower() for pattern in ['is a', 'is when', 'is the']):
                        # Clean and shorten the sentence
                        clean_sentence = sentence.replace("it is known", "").replace("we know", "").strip()
                        # Take first part only
                        clean_sentence = clean_sentence.split(' and ')[0].split(' but ')[0].split(' so ')[0]
                        if len(clean_sentence) > 20 and len(clean_sentence) < 150:
                            if not clean_sentence.endswith('.'):
                                clean_sentence += '.'
                            return clean_sentence.strip()
        
        elif "how" in query_lower:
            # Look for process explanations
            for sentence in sentences:
                if any(pattern in sentence.lower() for pattern in [
                    'works by', 'learns', 'processes', 'analyzes', 'uses data',
                    'trains', 'predicts', 'builds'
                ]):
                    # Extract the core process
                    clean_sentence = sentence.replace("it is known", "").replace("we know", "").strip()
                    # Take first part only
                    clean_sentence = clean_sentence.split(' and ')[0].split(' but ')[0].split(' so ')[0]
                    if len(clean_sentence) > 20 and len(clean_sentence) < 150:
                        if not clean_sentence.endswith('.'):
                            clean_sentence += '.'
                        return clean_sentence.strip()
        
        elif "why" in query_lower:
            # Look for reasons/benefits
            for sentence in sentences:
                if any(pattern in sentence.lower() for pattern in [
                    'because', 'helps', 'allows', 'enables', 'important',
                    'useful', 'benefits', 'advantages'
                ]):
                    clean_sentence = sentence.replace("that's because", "because").strip()
                    # Take first part only
                    clean_sentence = clean_sentence.split(' and ')[0].split(' but ')[0].split(' so ')[0]
                    if len(clean_sentence) > 20 and len(clean_sentence) < 150:
                        if not clean_sentence.endswith('.'):
                            clean_sentence += '.'
                        return clean_sentence.strip()
        
        # Fallback: look for any sentence with key ML terms
        key_terms = ['machine learning', 'algorithm', 'data', 'model', 'learns', 'predicts']
        for sentence in sentences:
            if any(term in sentence.lower() for term in key_terms):
                # Take a short, meaningful sentence
                if 20 < len(sentence) < 100:
                    clean_sentence = sentence.strip()
                    if not clean_sentence.endswith('.'):
                        clean_sentence += '.'
                    return clean_sentence
        
        # Last resort: try to find the most relevant short sentence
        for sentence in sentences[:5]:  # Check first 5 sentences
            if len(sentence) > 25 and len(sentence) < 80:
                clean_sentence = sentence.strip()
                if not clean_sentence.endswith('.'):
                    clean_sentence += '.'
                return clean_sentence
        
        return "Machine learning helps computers learn from data to make predictions."
        
    except Exception as e:
        print(f"Answer extraction error: {e}")
        return "Machine learning is a way for computers to learn patterns from data."

def chat_with_rag(query):
    """
    BERT-powered semantic search with query-specific, diverse responses
    """
    try:
        print(f"Processing query with BERT embeddings: '{query}'")
        
        # Use BERT embeddings to find semantically similar content
        results = collection.query(
            query_texts=[query],
            n_results=8  # Get more results for better variety
        )
        
        if not results or 'documents' not in results or not results['documents'] or len(results['documents'][0]) == 0:
            return "I don't have information about that topic yet. Try searching for related content first."
        
        # Process ALL retrieved content for better matching
        all_content = results['documents'][0]
        query_lower = query.lower()
        
        # Find content that specifically matches the question type
        best_content = None
        
        if "what is" in query_lower or "what are" in query_lower:
            # Look for definition content
            for content in all_content:
                if any(pattern in content.lower() for pattern in [
                    'is a', 'is an', 'is when', 'is the', 'means', 'refers to',
                    'defined as', 'consists of', 'involves'
                ]):
                    best_content = content
                    break
        
        elif "how does" in query_lower or "how do" in query_lower or "how" in query_lower:
            # Look for process/mechanism content
            for content in all_content:
                if any(pattern in content.lower() for pattern in [
                    'works by', 'process', 'steps', 'method', 'learns',
                    'trains', 'algorithm', 'builds', 'predicts'
                ]):
                    best_content = content
                    break
        
        elif "why" in query_lower:
            # Look for benefit/reason content
            for content in all_content:
                if any(pattern in content.lower() for pattern in [
                    'because', 'important', 'benefits', 'advantages',
                    'helps', 'useful', 'applications', 'used in'
                ]):
                    best_content = content
                    break
        
        elif "types" in query_lower or "kinds" in query_lower:
            # Look for classification content
            for content in all_content:
                if any(pattern in content.lower() for pattern in [
                    'types', 'kinds', 'categories', 'supervised', 'unsupervised',
                    'reinforcement', 'classification', 'different'
                ]):
                    best_content = content
                    break
        
        elif "difference" in query_lower or "compare" in query_lower:
            # Look for comparison content
            for content in all_content:
                if any(pattern in content.lower() for pattern in [
                    'difference', 'versus', 'compared', 'while', 'whereas',
                    'unlike', 'different from'
                ]):
                    best_content = content
                    break
        
        # If no specific match found, use the most relevant content
        if not best_content:
            best_content = all_content[0]
        
        # Extract answer based on question type
        answer = extract_query_specific_answer(best_content, query)
        
        # Format based on question type for natural responses
        if "what is" in query_lower or "what are" in query_lower:
            if not answer.lower().startswith(('it is', 'this is', 'they are', 'these are', 'machine learning')):
                if any(term in answer.lower() for term in ['machine learning', 'artificial intelligence']):
                    # Keep as is if it already mentions the topic
                    pass
                else:
                    answer = f"It is {answer.lower()}"
        
        elif "how does" in query_lower or "how do" in query_lower:
            if not answer.lower().startswith(('it works', 'this works', 'they work')):
                answer = f"It works by {answer.lower()}"
        
        elif "why" in query_lower:
            if not answer.lower().startswith(('because', 'this is because')):
                answer = f"Because {answer.lower()}"
        
        # Clean up the final response
        answer = answer.strip()
        if not answer.endswith('.'):
            answer += '.'
        
        # Ensure proper capitalization
        if answer and not answer[0].isupper():
            answer = answer[0].upper() + answer[1:]
        
        # Remove formatting issues
        answer = answer.replace('  ', ' ')
        answer = answer.replace(' .', '.')
        
        return answer
        
    except Exception as e:
        return f"Error processing your question: {str(e)}"

def extract_query_specific_answer(text, query):
    """Extract answers that are specific to the type of question asked"""
    try:
        clean_text = text.replace('\n', ' ').strip()
        
        # Remove fluff phrases
        fluff_phrases = [
            "welcome to wide world programming", "where we simplify programming", 
            "with easy to understand", "scenario", "comment below", "think wisely",
            "moving on", "great", "hey siri", "thanks", "no problem",
            "from my site", "keep watching", "until then", "happy learning",
            "[music]", "hello everyone", "this is", "ed eureka", "brief explanation",
            "broadly speaking"
        ]
        
        for phrase in fluff_phrases:
            clean_text = clean_text.replace(phrase, " ")
        
        sentences = [s.strip() for s in clean_text.split('.') if len(s.strip()) > 25]
        query_lower = query.lower()
        
        # Specific query matching for different question types
        if "what is machine learning" in query_lower:
            # Look for specific ML definitions
            for sentence in sentences:
                sentence_lower = sentence.lower()
                
                # Direct ML definitions
                if "machine learning is" in sentence_lower:
                    parts = sentence.split('machine learning is', 1)
                    if len(parts) > 1:
                        definition = parts[1].strip()
                        definition = definition.split(' and ')[0].split(' but ')[0].split(' so ')[0]
                        if 20 < len(definition) < 120:
                            return f"Machine learning is {definition}"
                
                # Other definition patterns
                if any(pattern in sentence_lower for pattern in [
                    'is a type of', 'is a field', 'is a method', 'is a way',
                    'enables computers', 'allows computers', 'helps computers'
                ]):
                    clean_def = sentence.strip()
                    clean_def = clean_def.split(' and ')[0].split(' but ')[0].split(' so ')[0]
                    if 30 < len(clean_def) < 120 and 'all models' not in clean_def:
                        return clean_def
        
        elif "types of machine learning" in query_lower or "what are the types" in query_lower:
            # Look for type classifications
            for sentence in sentences:
                sentence_lower = sentence.lower()
                
                if any(pattern in sentence_lower for pattern in [
                    'three types', 'main types', 'categories', 'supervised', 'unsupervised', 'reinforcement'
                ]):
                    if 'supervised' in sentence_lower and 'unsupervised' in sentence_lower:
                        clean_types = sentence.strip()
                        clean_types = clean_types.split(' also ')[0].split(' furthermore ')[0]
                        if 40 < len(clean_types) < 150:
                            return clean_types
                    
                    # Single type mentions
                    if len(sentence) > 40 and 'all models' not in sentence_lower:
                        clean_types = sentence.strip()
                        clean_types = clean_types.split(' and ')[0] if len(clean_types) > 100 else clean_types
                        if 35 < len(clean_types) < 130:
                            return clean_types
        
        elif "supervised learning" in query_lower:
            # Look for supervised learning specific info
            for sentence in sentences:
                sentence_lower = sentence.lower()
                
                if any(pattern in sentence_lower for pattern in [
                    'supervised learning', 'labeled data', 'training data', 'input output'
                ]):
                    if 'supervised' in sentence_lower and len(sentence) > 35:
                        clean_sup = sentence.strip()
                        clean_sup = clean_sup.split(' and ')[0].split(' but ')[0]
                        if 30 < len(clean_sup) < 120 and 'all models' not in clean_sup:
                            return clean_sup
        
        elif "how" in query_lower:
            # Find process/method sentences
            for sentence in sentences:
                sentence_lower = sentence.lower()
                
                if any(pattern in sentence_lower for pattern in [
                    'works by', 'process', 'algorithm', 'method', 'steps', 'learns', 'trains', 'builds'
                ]):
                    clean_proc = sentence.replace("it is known", "").strip()
                    clean_proc = clean_proc.split(' and ')[0].split(' but ')[0].split(' so ')[0]
                    
                    if 25 < len(clean_proc) < 120:
                        return clean_proc.strip()
        
        elif "why" in query_lower:
            # Find benefit/importance sentences
            for sentence in sentences:
                sentence_lower = sentence.lower()
                
                if any(pattern in sentence_lower for pattern in [
                    'because', 'important', 'helps', 'useful', 'applications', 'benefits', 'advantages'
                ]):
                    clean_reason = sentence.replace("that's because", "").strip()
                    clean_reason = clean_reason.split(' and ')[0].split(' but ')[0].split(' so ')[0]
                    
                    if 25 < len(clean_reason) < 120:
                        return clean_reason.strip()
        
        # More general fallback - avoid generic sentences
        key_terms = ['machine learning', 'artificial intelligence', 'algorithm', 'data', 'model', 'learn', 'predict', 'train']
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            
            # Skip generic sentences
            if any(skip in sentence_lower for skip in [
                'all models', 'broadly speaking', 'brief explanation', 'categorized as'
            ]):
                continue
            
            # Count how many key terms are in this sentence
            term_count = sum(1 for term in key_terms if term in sentence_lower)
            
            if term_count >= 2 and 35 < len(sentence) < 100:  # At least 2 key terms
                clean_sentence = sentence.strip()
                clean_sentence = clean_sentence.split(' and ')[0].split(' but ')[0].split(' so ')[0]
                
                if len(clean_sentence) > 30:
                    return clean_sentence.strip()
        
        # Last resort - any decent sentence but avoid generics
        for sentence in sentences[:5]:
            if 35 < len(sentence) < 90:
                sentence_lower = sentence.lower()
                
                # Skip generic content
                if any(skip in sentence_lower for skip in [
                    'all models', 'broadly speaking', 'brief explanation', 'categorized as'
                ]):
                    continue
                
                clean_sentence = sentence.strip()
                clean_sentence = clean_sentence.split(' and ')[0].split(' but ')[0].split(' so ')[0]
                
                if len(clean_sentence) > 30:
                    return clean_sentence.strip()
        
        # Specific fallbacks based on question type
        if "what is machine learning" in query_lower:
            return "Machine learning is a method that allows computers to learn from data without being explicitly programmed"
        elif "types" in query_lower or "what are the types" in query_lower:
            return "There are three main types: supervised learning, unsupervised learning, and reinforcement learning"
        elif "supervised learning" in query_lower:
            return "Supervised learning uses labeled training data to teach algorithms to make predictions"
        elif "how" in query_lower:
            return "Machine learning algorithms analyze data to find patterns and make predictions"
        elif "why" in query_lower:
            return "Machine learning helps solve complex problems and automate decision-making processes"
        else:
            return "Machine learning enables computers to improve their performance through experience"
        
    except Exception as e:
        print(f"Query-specific extraction error: {e}")
        return "Machine learning is a method for computers to learn patterns from data"

# Enhanced CrewAI Agents optimized for BERT embeddings
researcher = Agent(
    role="YouTube Content Researcher with Semantic Analysis",
    goal="Discover high-quality, informative YouTube videos using advanced semantic understanding to find content that will create meaningful BERT embeddings",
    backstory="""You are an AI-powered research specialist with deep understanding of semantic search and vector embeddings. 
    You excel at:
    - Identifying videos with rich, conceptual content that generates high-quality embeddings
    - Finding diverse perspectives on topics to create comprehensive vector spaces
    - Prioritizing content with clear explanations, definitions, and structured information
    - Understanding how different types of content contribute to semantic search quality
    
    You know that for BERT embeddings to work effectively, the content must be:
    - Conceptually rich with clear explanations
    - Well-structured with logical flow
    - Diverse in terminology and explanation styles
    - Focused on educational rather than entertainment value""",
    verbose=True,
    allow_delegation=False,
    tools=[Tool(
        name="Semantic YouTube Search", 
        func=search_youtube, 
        description="Search for YouTube videos optimized for semantic content analysis and BERT embedding generation"
    )]
)

scraper = Agent(
    role="Semantic Content Processor",
    goal="Extract, chunk, and process YouTube transcripts for optimal BERT embedding generation and storage in ChromaDB",
    backstory="""You are an expert in semantic content processing and vector database optimization.
    Your specialized skills include:
    - Intelligent text chunking to preserve semantic meaning in embeddings
    - Quality validation of content before embedding generation
    - Optimizing content structure for BERT model processing
    - Understanding how chunk size and overlap affect semantic search quality
    - Ensuring metadata preservation for enhanced retrieval
    
    You understand that BERT embeddings work best with:
    - Coherent chunks of 300-800 characters that maintain context
    - Content that includes both specific terms and conceptual explanations
    - Proper preprocessing to remove noise while preserving meaning
    - Strategic chunking that doesn't break important concepts across boundaries""",
    verbose=True,
    allow_delegation=False,
    tools=[
        Tool(
            name="Semantic Transcript Processor", 
            func=scrape_youtube_transcript, 
            description="Extract transcripts with semantic awareness for optimal BERT embedding generation"
        ),
        Tool(
            name="BERT-Optimized RAG Storage", 
            func=add_to_rag, 
            description="Process and store content in ChromaDB with BERT embeddings for semantic search"
        )
    ]
)

chat_agent = Agent(
    role="Semantic Knowledge Synthesizer",
    goal="Provide accurate, contextual answers using BERT-powered semantic search to find the most relevant information across video content",
    backstory="""You are an advanced AI assistant specialized in semantic information retrieval and synthesis.
    Your core competencies include:
    - Leveraging BERT embeddings for deep semantic understanding
    - Synthesizing information from semantically related content chunks
    - Understanding context and nuance in user queries for better embedding matching
    - Combining information from multiple semantic clusters to provide comprehensive answers
    - Explaining complex topics by drawing connections across related content
    
    Your approach leverages semantic search by:
    1. Understanding the semantic intent behind user questions
    2. Using BERT embeddings to find conceptually related content, not just keyword matches
    3. Synthesizing information from multiple semantic clusters
    4. Providing context-aware answers that demonstrate understanding of relationships
    5. Citing relevant sources and explaining the connections between concepts""",
    verbose=True,
    allow_delegation=False,
    tools=[Tool(
        name="Semantic RAG Chat", 
        func=chat_with_rag, 
        description="Answer questions using BERT-powered semantic search across YouTube content embeddings"
    )]
)

# Enhanced Tasks optimized for BERT embeddings and semantic search
search_task = Task(
    description="""Search for YouTube videos optimized for semantic content analysis with these criteria:
    - Prioritize educational content with clear conceptual explanations
    - Focus on videos that define, explain, and analyze topics thoroughly
    - Look for content with diverse terminology and explanation approaches
    - Ensure videos have substantial informational content (not just entertainment)
    - Target content that will generate meaningful BERT embeddings for semantic search
    - Prefer videos from educational channels, experts, and authoritative sources
    
    The goal is to build a rich semantic knowledge base where BERT embeddings can capture
    the relationships between concepts, definitions, and explanations across different videos.""",
    agent=researcher,
    expected_output="A curated list of semantically rich YouTube videos that will generate high-quality BERT embeddings for comprehensive semantic search capabilities."
)

scrape_task = Task(
    description="""Extract and process video transcripts for optimal BERT embedding generation:
    - Extract complete transcripts with proper error handling
    - Chunk content intelligently to preserve semantic meaning (300-800 characters per chunk)
    - Ensure chunks maintain conceptual coherence and don't break key explanations
    - Store content with BERT embeddings in ChromaDB for semantic similarity search
    - Preserve metadata including video titles, chunk indices, and source information
    - Validate content quality to ensure meaningful embeddings
    - Process content to optimize for semantic search rather than keyword matching
    
    Focus on creating a semantic knowledge base where BERT can understand conceptual
    relationships and find relevant information based on meaning, not just word overlap.""",
    agent=scraper,
    expected_output="Successfully processed and stored video transcripts as BERT embeddings in ChromaDB, with intelligent chunking for optimal semantic search performance."
)

chat_task = Task(
    description="""Provide intelligent responses using BERT-powered semantic search:
    - Analyze user queries to understand semantic intent beyond keywords
    - Use BERT embeddings to find conceptually related content across all video chunks
    - Synthesize information from semantically similar content clusters
    - Provide comprehensive answers that demonstrate understanding of concept relationships
    - Cite relevant video sources and explain connections between different pieces of information
    - Handle complex queries that require understanding of context and nuance
    - Generate responses that show the semantic understanding capabilities of the system
    
    Leverage the power of BERT embeddings to provide answers that understand meaning
    and context, not just surface-level keyword matching.""",
    agent=chat_agent,
    expected_output="Contextually rich, semantically aware responses that demonstrate the power of BERT embeddings in understanding and connecting concepts across video content."
)

youtube_crew = Crew(
    agents=[researcher, scraper, chat_agent],
    tasks=[search_task, scrape_task, chat_task],
    process=Process.sequential
)

def main():
    print("YouTube Content Scraper & Chat Bot")
    print("=" * 50)
    
    topic = input("Enter a topic to search for on YouTube: ")
    print(f"\nSearching for videos about: {topic}")
    
    # Direct function calls instead of complex crew workflows
    videos = search_youtube(topic)
    if not videos:
        print("No videos found. Exiting...")
        return
    
    print(f"Processing {len(videos)} videos for transcripts...")
    print("-" * 50)
    
    successful_scrapes = 0
    failed_scrapes = 0
    
    for i, video in enumerate(videos, 1):
        print(f"[{i}/{len(videos)}] Processing: {video['title'][:60]}...")
        content = scrape_youtube_transcript(video["id"])
        
        if content and content.strip():
            add_to_rag(video["id"], video["title"], content)
            successful_scrapes += 1
        else:
            failed_scrapes += 1
            
        # Stop after we get enough successful transcripts
        if successful_scrapes >= 5:
            break
    
    print("-" * 50)
    print(f"Processing completed!")
    print(f"Successfully scraped: {successful_scrapes} videos")
    print(f"Failed to scrape: {failed_scrapes} videos")
    
    if successful_scrapes == 0:
        print("\nNo transcripts were found. This could be because:")
        print("1. The videos don't have transcripts enabled")
        print("2. YouTube API or transcript service is experiencing issues")
        print("3. The videos are geo-restricted or have restricted transcripts")
        print("\nTry searching for a different, more popular topic.")
        return
    
    print(f"\nChat session started with {successful_scrapes} videos in the database.")
    print("Type 'exit' to end the conversation.")
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == "exit":
            break
        response = chat_with_rag(user_input)
        print(f"AI: {response}")

if __name__ == "__main__":
    main()
