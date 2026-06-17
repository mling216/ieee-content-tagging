#!/usr/bin/env python
"""
Quick Start Script for IEEE Content Tagging

This script sets up the environment and runs a basic classification.
"""

import sys
from pathlib import Path

def main():
    print("="*80)
    print("IEEE Content Tagging System - Quick Start")
    print("="*80)
    
    project_root = Path(__file__).parent
    
    # Check dependencies
    print("\n1. Checking dependencies...")
    try:
        import sentence_transformers
        print("   ✓ sentence-transformers installed")
    except ImportError:
        print("   ✗ sentence-transformers not installed")
        print("   Run: pip install -r requirements.txt")
        return 1
    
    try:
        import anthropic
        print("   ✓ anthropic installed")
    except ImportError:
        print("   ✗ anthropic not installed")
        print("   Run: pip install -r requirements.txt")
        return 1
    
    # Check configuration
    print("\n2. Checking configuration...")
    env_file = project_root / '.env'
    if not env_file.exists():
        print("   ⚠ .env file not found")
        print("   Creating from template...")
        template = project_root / '.env.template'
        if template.exists():
            import shutil
            shutil.copy(template, env_file)
            print(f"   ✓ Created .env (please add your API key)")
        else:
            print("   ✗ .env.template not found")
            return 1
    else:
        print("   ✓ .env file exists")
    
    # Check data
    print("\n3. Checking data files...")
    taxonomy_csv = project_root / 'data' / 'ieee_taxonomy.csv'
    if not taxonomy_csv.exists():
        print("   ⚠ Taxonomy CSV not found. Extracting from XML...")
        try:
            from src.extract_taxonomy import extract_taxonomy
            taxonomy_xml = project_root / 'taxonomy' / 'ieee-taxonomy-2025.xml'
            extract_taxonomy(taxonomy_xml, taxonomy_csv)
            print(f"   ✓ Extracted taxonomy to {taxonomy_csv}")
        except Exception as e:
            print(f"   ✗ Failed to extract taxonomy: {e}")
            return 1
    else:
        print("   ✓ Taxonomy CSV exists")
    
    papers_dir = project_root / 'papers'
    if not papers_dir.exists():
        print(f"   ⚠ Papers directory not found at {papers_dir}")
        return 1
    
    paper_files = list(papers_dir.glob('*.txt'))
    if not paper_files:
        print(f"   ⚠ No .txt files found in {papers_dir}")
        return 1
    
    print(f"   ✓ Found {len(paper_files)} paper(s)")
    
    # Run pipeline
    print("\n4. Running classification pipeline...")
    print("   This may take a moment on first run (downloading embeddings model)")
    print()
    
    try:
        from src.pipeline import ClassificationPipeline
        
        output_csv = project_root / 'results' / 'classifications.csv'
        
        pipeline = ClassificationPipeline(
            taxonomy_csv=taxonomy_csv,
            papers_dir=papers_dir,
            output_csv=output_csv,
            use_llm=True
        )
        pipeline.run()
        
        print("\n" + "="*80)
        print(f"✓ Classification complete!")
        print(f"Results saved to: {output_csv}")
        print("="*80)
        
        return 0
    
    except Exception as e:
        print(f"✗ Error during classification: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
