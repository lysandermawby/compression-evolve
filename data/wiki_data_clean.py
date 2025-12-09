#!/usr/bin/python
"""
clean up the wikipedia dump to give clean english text

Removes article breaks, headers, and other formatting artefacts to give as close to a clear distribution of english text as is available.
"""

# package imports
import xml.etree.ElementTree as ET
import wikitextparser as wtp
import re
from pathlib import Path
import click
from tqdm import tqdm


def clean_wikipedia_text(wikitext):
    """Convert wikitext to plain English with no formatting"""
    if not wikitext:
        return ""
    
    # Parse the wikitext
    parsed = wtp.parse(wikitext)
    
    # Get plain text directly without modifications to avoid index corruption
    text = parsed.plain_text()
    
    # Remove wiki links but keep the text: [[Link|Text]] -> Text, [[Link]] -> Link
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)
    
    # Remove external links: [http://... text] -> text
    text = re.sub(r'\[https?://[^\s\]]+ ([^\]]+)\]', r'\1', text)
    text = re.sub(r'\[https?://[^\s\]]+\]', '', text)
    
    # Remove bare URLs
    text = re.sub(r'https?://[^\s]+', '', text)
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Remove wiki formatting
    text = re.sub(r"'{2,}", '', text)  # Remove bold/italic markers
    text = re.sub(r'^[=]+.*?[=]+$', '', text, flags=re.MULTILINE)  # Remove headers
    text = re.sub(r'^\*+\s', '', text, flags=re.MULTILINE)  # Remove bullet points
    text = re.sub(r'^[:;#]+\s', '', text, flags=re.MULTILINE)  # Remove list markers
    
    # Clean up whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)  # Max 2 consecutive newlines
    text = re.sub(r' {2,}', ' ', text)  # Remove multiple spaces
    text = re.sub(r'\n ', '\n', text)  # Remove spaces at line start
    
    # Remove lines that are too short (likely artifacts)
    lines = [line.strip() for line in text.split('\n') if len(line.strip()) > 20]
    
    return '\n'.join(lines)

def extract_plain_text_from_wikipedia_xml(xml_file, min_text_length=200):
    """Extract plain English text from Wikipedia XML export"""
    
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    # MediaWiki namespace
    ns = {'mw': 'http://www.mediawiki.org/xml/export-0.11/'}
    
    articles = []

    pages = root.findall('mw:page', ns)
    for page in tqdm(pages, desc="Processing pages"):
        # Skip redirects
        if page.find('mw:redirect', ns) is not None:
            continue
        
        title = page.find('mw:title', ns).text
        
        # Skip special pages (Talk, User, Wikipedia, etc.)
        if ':' in title:
            continue
        
        revision = page.find('mw:revision', ns)
        if revision is not None:
            text_element = revision.find('mw:text', ns)
            if text_element is not None and text_element.text:
                # Convert to plain text
                plain_text = clean_wikipedia_text(text_element.text)
                
                # Only keep if substantial text remains
                if len(plain_text) >= min_text_length:
                    articles.append({
                        'title': title,
                        'text': plain_text
                    })
    
    return articles


@click.command(context_settings=dict(help_option_names=['-h', '--help'], show_default=True))
def main():
    """executing the main script logic"""
    raw_data_dir = Path("raw_data")
    data_path = raw_data_dir / "wiki_data.xml"
    articles = extract_plain_text_from_wikipedia_xml(data_path)

    text_file_path = raw_data_dir / "all_articles.txt"

    # Save with just paragraph breaks between articles
    with open(text_file_path, 'w', encoding='utf-8') as f:
        for article in articles:
            f.write(article['text'])
            f.write('\n\n')  # Double newline between articles

    print(f"Saved {len(articles)} articles as continuous text")


if __name__ == '__main__':
    # Usage
    main()
