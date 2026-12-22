import uuid
import datetime
import chromadb
from sqlalchemy import Column, String, DateTime, Text, create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from embedding_client import get_embeddings
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
)


chroma_client = chromadb.PersistentClient(path="./jarvis_memory")
collection = chroma_client.get_or_create_collection(name="chat_history")


engine = create_engine(
    "sqlite:///jarvis_chats.db",
    connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class ChatMessage(Base):
    __tablename__ = "chats"

    id = Column(String, primary_key=True) 
    role = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)  


Base.metadata.create_all(engine)


def save_chat_to_db(role, content):
    msg_id = str(uuid.uuid4())

    try:
     
        vector = get_embeddings(content)

        
        db = SessionLocal()
        new_msg = ChatMessage(id=msg_id, role=role, content=content)
        db.add(new_msg)
        db.commit()
        db.close()

     
        collection.add(
            ids=[msg_id],
            embeddings=[vector],
            metadatas=[{"role": role}]
        )

        # print(f"Saved {msg_id} | len={len(vector)}")

    except Exception as e:
        print(f"Save failed: {e}")






def get_recent_context(limit=10):
    db = SessionLocal()

    recent_messages = (
        db.query(ChatMessage)
        .order_by(ChatMessage.timestamp.desc())
        .limit(limit)
        .all()
    )

    db.close()

    recent_messages.reverse()

    context = []

    for msg in recent_messages:
        if msg.role == "user":
            context.append(HumanMessage(content=msg.content))
        elif msg.role == "assistant":
            context.append(AIMessage(content=msg.content))
        elif msg.role == "system":
            context.append(SystemMessage(content=msg.content))

    return context

def get_similar_chats(query: str, k: int = 5):

    try:
        vector = get_embeddings(query)
        
        results = collection.query(
            query_embeddings=[vector],
            n_results=k
        )
        
        if not results or not results['ids'] or not results['ids'][0]:
            return []
            
        chat_ids = results['ids'][0]
        
        db = SessionLocal()
        similar_messages = db.query(ChatMessage).filter(ChatMessage.id.in_(chat_ids)).all()
        db.close()
        
        # Keep them in the order of similarity (closest first)
        msg_dict = {msg.id: msg for msg in similar_messages}
        
        context = []
        for msg_id in chat_ids:
            if msg_id in msg_dict:
                msg = msg_dict[msg_id]
                meta = {"timestamp": msg.timestamp.strftime("%Y-%m-%d %H:%M:%S")} if msg.timestamp else {}
                if msg.role == "user":
                    context.append(HumanMessage(content=msg.content, additional_kwargs=meta))
                elif msg.role == "assistant":
                    context.append(AIMessage(content=msg.content, additional_kwargs=meta))
                elif msg.role == "system":
                    context.append(SystemMessage(content=msg.content, additional_kwargs=meta))
                    
        return context

    except Exception as e:
        print(f"Similarity search failed: {e}")
        return []
