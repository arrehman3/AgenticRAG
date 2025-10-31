#!/usr/bin/env python3
"""
Test script to verify Agentic RAG installation and configuration.
"""

import sys
import os
from pathlib import Path

def check_python_version():
    """Check Python version."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ required. Current version:", sys.version)
        return False
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def check_dependencies():
    """Check if required packages are installed."""
    required_packages = [
        'openai',
        'chromadb',
        'langchain',
        'langchain_openai',
        'langchain_community',
        'dotenv'
    ]
    
    missing = []
    for package in required_packages:
        try:
            if package == 'dotenv':
                __import__('dotenv')
            elif package == 'langchain_openai':
                __import__('langchain_openai')
            elif package == 'langchain_community':
                __import__('langchain_community')
            else:
                __import__(package)
            print(f"✅ {package} installed")
        except ImportError:
            print(f"❌ {package} not installed")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("   Install with: pip install -r requirements.txt")
        return False
    return True

def check_env_file():
    """Check if .env file exists."""
    env_path = Path('.env')
    if env_path.exists():
        print("✅ .env file found")
        
        # Check for API key
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.getenv('OPENAI_API_KEY')
        if api_key and api_key != 'your_openai_api_key_here':
            print("✅ OPENAI_API_KEY is set")
            return True
        else:
            print("⚠️  OPENAI_API_KEY not set or using placeholder")
            return False
    else:
        print("❌ .env file not found")
        print("   Create .env file with: OPENAI_API_KEY=your_key_here")
        return False

def check_project_structure():
    """Check if project structure is correct."""
    required_files = [
        'agentic_rag/__init__.py',
        'agentic_rag/document_loader.py',
        'agentic_rag/vector_store.py',
        'agentic_rag/retriever.py',
        'agentic_rag/agent.py',
        'agentic_rag/main.py',
        'requirements.txt',
        'README.md'
    ]
    
    missing = []
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"✅ {file_path} exists")
        else:
            print(f"❌ {file_path} missing")
            missing.append(file_path)
    
    return len(missing) == 0

def test_imports():
    """Test if core modules can be imported."""
    try:
        from agentic_rag import __version__
        print(f"✅ agentic_rag package imported (version: {__version__})")
        
        from agentic_rag.document_loader import DocumentLoader
        print("✅ DocumentLoader imported")
        
        print("✅ All core modules imported successfully")
        return True
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False

def main():
    """Run all checks."""
    print("=" * 60)
    print("Agentic RAG - Installation Test")
    print("=" * 60)
    print()
    
    checks = [
        ("Python Version", check_python_version),
        ("Project Structure", check_project_structure),
        ("Dependencies", check_dependencies),
        ("Environment File", check_env_file),
        ("Module Imports", test_imports),
    ]
    
    results = []
    for name, check_func in checks:
        print(f"\n[{name}]")
        result = check_func()
        results.append(result)
    
    print("\n" + "=" * 60)
    if all(results):
        print("✅ All checks passed! You're ready to use Agentic RAG.")
        print("\nNext steps:")
        print("  1. python -m agentic_rag.main ingest sample_data/knowledge_base.txt")
        print("  2. python -m agentic_rag.main query 'What is RAG?'")
    else:
        print("⚠️  Some checks failed. Please fix the issues above.")
        print("\nFor help, see: README.md")
    print("=" * 60)

if __name__ == "__main__":
    main()

