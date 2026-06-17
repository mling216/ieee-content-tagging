"""
Extract IEEE Taxonomy from RDF/XML and convert to CSV with hierarchy paths.

This script parses the IEEE taxonomy RDF/XML file and extracts all topics with
their hierarchy paths. The hierarchy is represented using "//" as separator.

Usage:
    python src/extract_taxonomy.py
"""

import csv
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote
from collections import defaultdict

def extract_taxonomy(xml_path: Path, output_csv: Path):
    """
    Extract taxonomy from RDF/XML and save to CSV.
    
    Args:
        xml_path: Path to the IEEE taxonomy RDF/XML file
        output_csv: Path to save the output CSV file
    """
    # Parse XML
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Define namespaces
    namespaces = {
        'rdf': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#',
        'rdfs': 'http://www.w3.org/2000/01/rdf-schema#',
        'skos': 'http://www.w3.org/2004/02/skos/core#'
    }
    
    # Extract all topics and their properties
    topics = {}  # topic_id -> {label, broader}
    
    for description in root.findall('rdf:Description', namespaces):
        about_url = description.get(f'{{{namespaces["rdf"]}}}about')
        
        if not about_url:
            continue
        
        # Extract topic ID from URL
        topic_id = unquote(about_url.split('/')[-1]).replace('_', ' ').title()
        
        # Extract label
        label_elem = description.find('rdfs:label', namespaces)
        label = label_elem.text if label_elem is not None else topic_id
        
        # Extract broader (parent) topics
        broader_elems = description.findall('skos:broader', namespaces)
        broader_ids = []
        for broader in broader_elems:
            broader_url = broader.get(f'{{{namespaces["rdf"]}}}resource')
            if broader_url:
                broader_id = unquote(broader_url.split('/')[-1])
                broader_ids.append(broader_id)
        
        topics[about_url] = {
            'url': about_url,
            'label': label,
            'topic_id': about_url.split('/')[-1],
            'broader': broader_ids
        }
    
    print(f"Extracted {len(topics)} topics from {xml_path.name}")
    
    # Build hierarchy paths by traversing upward from each topic
    def build_hierarchy_path(topic_url, visited=None):
        """Build the hierarchy path from a topic to its root."""
        if visited is None:
            visited = set()
        
        if topic_url in visited:
            return []  # Avoid circular references
        
        visited.add(topic_url)
        
        if topic_url not in topics:
            return []
        
        topic_info = topics[topic_url]
        
        if not topic_info['broader']:
            # Root topic
            return [topic_info['label']]
        
        # Recursively build paths from parents
        paths = []
        for parent_id in topic_info['broader']:
            parent_url = f"https://ieee-taxonomy.org/{parent_id}"
            parent_paths = build_hierarchy_path(parent_url, visited.copy())
            
            for parent_path in parent_paths:
                paths.append(parent_path + '//' + topic_info['label'])
        
        if not paths:
            # If no valid parent path, just use the topic itself
            paths = [topic_info['label']]
        
        return paths
    
    # Create CSV with topics and their hierarchy
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['topic', 'hierarchy', 'topic_id', 'url'])
        writer.writeheader()
        
        for topic_url, topic_info in sorted(topics.items()):
            topic_label = topic_info['label']
            topic_id = topic_info['topic_id']
            
            # Build all hierarchy paths for this topic
            hierarchy_paths = build_hierarchy_path(topic_url)
            
            # Use the shortest or primary path
            if hierarchy_paths:
                hierarchy = hierarchy_paths[0]  # Take the first path
            else:
                hierarchy = topic_label
            
            writer.writerow({
                'topic': topic_label,
                'hierarchy': hierarchy,
                'topic_id': topic_id,
                'url': topic_url
            })
    
    print(f"Saved {len(topics)} topics to {output_csv}")


if __name__ == '__main__':
    project_root = Path(__file__).parent.parent
    xml_file = project_root / 'taxonomy' / 'ieee-taxonomy-2025.xml'
    output_file = project_root / 'data' / 'ieee_taxonomy.csv'
    
    if not xml_file.exists():
        print(f"Error: XML file not found at {xml_file}")
        exit(1)
    
    extract_taxonomy(xml_file, output_file)
    print(f"\nTaxonomy extraction complete!")
    print(f"Output file: {output_file}")
