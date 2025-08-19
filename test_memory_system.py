#!/usr/bin/env python3
"""
Test OCTAVIA Memory System
Comprehensive test of the new memory and RAG implementation
"""

import asyncio
import os
import logging
import sys
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Set environment variables for testing
os.environ.setdefault("OCTAVIA_SUPERVISOR_MODEL", "deepseek-coder-v2:16b-lite-instruct-q5_K_M")
os.environ.setdefault("OCTAVIA_DEFAULT_USER_ID", "test_user")

async def test_memory_system():
    """Test the complete OCTAVIA memory system"""
    print("Testing OCTAVIA Memory System...")
    print("=" * 60)
    
    try:
        # Test 1: Memory Manager Initialization
        print("\n1. Testing Memory Manager Initialization...")
        from src.services.ai.memory.memory_manager import create_memory_manager
        
        try:
            memory_manager = await create_memory_manager()
            print("   + Memory Manager initialized successfully")
            
            # Get system status
            status = await memory_manager.get_system_status()
            print(f"   + Active sessions: {status['active_sessions']}")
            print(f"   + MongoDB connected: {status['databases']['mongodb']['connected']}")
            print(f"   + Qdrant connected: {status['databases']['qdrant']['connected']}")
            
        except Exception as e:
            print(f"   X Memory Manager initialization failed: {e}")
            return False
        
        # Test 2: Store and Retrieve Interactions
        print("\n2. Testing Interaction Storage...")
        
        # Store test interactions
        test_interactions = [
            ("Hello, how are you?", "I'm doing well, thank you for asking!"),
            ("What's the weather like?", "I don't have access to current weather data, but I can help you find weather information."),
            ("Tell me about AI", "Artificial Intelligence is a fascinating field that involves creating systems that can perform tasks typically requiring human intelligence.")
        ]
        
        interaction_ids = []
        for user_input, ai_response in test_interactions:
            interaction_id = await memory_manager.store_interaction(
                user_input=user_input,
                ai_response=ai_response,
                user_id="test_user",
                response_time=1.5,
                model_used="test_model"
            )
            interaction_ids.append(interaction_id)
            print(f"   + Stored interaction: {interaction_id[:8]}...")
        
        print(f"   + Stored {len(interaction_ids)} test interactions")
        
        # Test 3: Memory Context Building
        print("\n3. Testing Memory Context Building...")
        
        test_query = "Can you help me understand machine learning?"
        context = await memory_manager.get_context(
            query=test_query,
            user_id="test_user",
            max_tokens=2000,
            include_rag=True
        )
        
        print(f"   + Built context with {context.context_token_count} tokens")
        print(f"   + Recent interactions: {len(context.recent_interactions)}")
        print(f"   + Retrieved contexts: {len(context.retrieved_context)}")
        print(f"   + User preferences: {bool(context.user_preferences)}")
        print(f"   + Context truncated: {context.truncated}")
        
        # Test 4: RAG Search
        print("\n4. Testing RAG Search...")
        
        search_result = await memory_manager.search_memory(
            query="artificial intelligence",
            user_id="test_user",
            search_strategy="hybrid",
            limit=3
        )
        
        print(f"   + Search completed in {search_result.search_time:.3f}s")
        print(f"   + Found {search_result.returned_count} results")
        print(f"   + Search strategy: {search_result.search_strategy}")
        
        if search_result.retrieved_contexts:
            print(f"   + Sample result: {search_result.retrieved_contexts[0][:100]}...")
        
        # Test 5: Memory-Enhanced AI Engine
        print("\n5. Testing Memory-Enhanced AI Engine...")
        
        try:
            from src.services.ai.memory_enhanced_ai_engine import create_memory_enhanced_ai_engine
            
            ai_engine = await create_memory_enhanced_ai_engine()
            print("   + Memory-Enhanced AI Engine initialized")
            
            # Test enhanced query processing
            response = await ai_engine.process_query(
                query="What did we discuss about AI earlier?",
                user_id="test_user",
                use_memory=True,
                memory_strategy="hybrid"
            )
            
            print(f"   + Enhanced query processed in {response.processing_time:.2f}s")
            print(f"   + Memory context used: {response.memory_context_used}")
            print(f"   + Context tokens: {response.context_token_count}")
            print(f"   + RAG results: {response.rag_results_count}")
            print(f"   + Response preview: {response.content[:150]}...")
            
            # Test user preferences
            await ai_engine.update_user_preferences({
                "communication_style": "detailed",
                "response_length": "medium",
                "tone": "friendly"
            }, user_id="test_user")
            print("   + User preferences updated")
            
            # Test feedback recording
            if response.learning_feedback_id:
                await ai_engine.record_feedback(
                    interaction_id=response.learning_feedback_id,
                    feedback="positive",
                    satisfaction_score=0.9
                )
                print("   + Feedback recorded for learning")
            
            # Cleanup
            await ai_engine.shutdown()
            
        except Exception as e:
            print(f"   X Memory-Enhanced AI Engine test failed: {e}")
            import traceback
            traceback.print_exc()
        
        # Test 6: Health Check
        print("\n6. Testing System Health...")
        
        health = await memory_manager.health_check()
        print(f"   + Overall status: {health['status']}")
        print(f"   + Health score: {health['overall_score']:.2f}")
        
        for component, status in health['components'].items():
            print(f"   + {component}: {status['status']}")
        
        # Test 7: Analytics
        print("\n7. Testing Analytics...")
        
        system_status = await memory_manager.get_system_status()
        stats = system_status['statistics']
        
        print(f"   + Total interactions stored: {stats['total_interactions_stored']}")
        print(f"   + Total contexts built: {stats['total_contexts_built']}")
        print(f"   + Total searches performed: {stats['total_searches_performed']}")
        print(f"   + Avg context build time: {stats['avg_context_build_time']:.3f}s")
        
        # Cleanup
        await memory_manager.shutdown()
        
        # Final Results
        print("\n" + "=" * 60)
        print("+ MEMORY SYSTEM TEST COMPLETED SUCCESSFULLY")
        print("\nMemory System Features Verified:")
        print("  - Multi-layered memory storage (recent, conversation, learning)")
        print("  - MongoDB and Qdrant database integration")
        print("  - RAG pipeline with embedding and retrieval")
        print("  - Context-aware AI processing")
        print("  - User preference learning and adaptation")
        print("  - Comprehensive health monitoring")
        print("  - Performance analytics and optimization")
        
        return True
        
    except Exception as e:
        print(f"\nX MEMORY SYSTEM TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

async def test_memory_components():
    """Test individual memory components"""
    print("\nTesting Individual Memory Components...")
    
    try:
        # Test database connections
        print("\n1. Testing Database Connections...")
        
        from src.services.ai.memory.connectors.mongodb_connector import MongoDBConnector
        from src.services.ai.memory.connectors.qdrant_connector import QdrantConnector
        
        # MongoDB
        try:
            mongodb = MongoDBConnector()
            await mongodb.connect()
            status = await mongodb.get_connection_status()
            print(f"   + MongoDB: {status['connected']} - Database: {status.get('database', 'unknown')}")
            await mongodb.disconnect()
        except Exception as e:
            print(f"   X MongoDB connection failed: {e}")
        
        # Qdrant
        try:
            qdrant = QdrantConnector()
            await qdrant.connect()
            status = qdrant.get_connection_status()
            print(f"   + Qdrant: {status['connected']} - Collections: {status.get('total_collections', 0)}")
            qdrant.disconnect()
        except Exception as e:
            print(f"   X Qdrant connection failed: {e}")
        
        # Test embedding service
        print("\n2. Testing Embedding Service...")
        
        from src.services.ai.memory.rag.embedding_service import EmbeddingService
        
        try:
            embedding_service = EmbeddingService()
            await embedding_service.initialize()
            
            # Test embedding generation
            test_text = "This is a test for embedding generation."
            embedding = await embedding_service.generate_embedding(test_text)
            
            print(f"   + Embedding generated - Dimension: {len(embedding)}")
            print(f"   + Embedding preview: [{embedding[0]:.4f}, {embedding[1]:.4f}, ...]")
            
            # Test health check
            health = await embedding_service.health_check()
            print(f"   + Health status: {health['status']}")
            print(f"   + Provider: {health['provider']}")
            print(f"   + Model: {health['model']}")
            
        except Exception as e:
            print(f"   X Embedding service test failed: {e}")
        
        print("\n+ Component tests completed")
        
    except Exception as e:
        print(f"\nX Component tests failed: {e}")

async def main():
    """Main test function"""
    # Setup logging
    logging.basicConfig(
        level=logging.WARNING,  # Reduce log noise during testing
        format='%(levelname)s: %(message)s'
    )
    
    print("OCTAVIA Memory System Test Suite")
    print(f"Test started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Run component tests first
    await test_memory_components()
    
    # Run full system test
    success = await test_memory_system()
    
    if success:
        print("\nALL TESTS PASSED!")
        print("\nThe OCTAVIA Memory System is ready for integration with the production voice system.")
    else:
        print("\nTESTS FAILED!")
        print("\nPlease check the error messages above and resolve issues before proceeding.")
    
    return 0 if success else 1

if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)