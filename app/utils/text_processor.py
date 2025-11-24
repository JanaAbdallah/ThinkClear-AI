import ollama
import re
from typing import List, Tuple

class TextProcessor:
    def __init__(self, model_name: str = "llama3.1:latest"):
        self.model_name = model_name
    
    def clean_text(self, raw_text: str) -> Tuple[str, str]:
        """
        Clean text: fix grammar, remove repetition, improve clarity
        Returns: (cleaned_text, insight)
        """
        prompt = f"""You are a helpful assistant that cleans up messy notes.

Task: Clean this text by:
1. Fixing grammar and spelling
2. Removing repetitive words/phrases
3. Making sentences clear and concise
4. Keeping the original meaning

Input text:
{raw_text}

Return ONLY the cleaned text, nothing else. No explanations, no preamble."""

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{'role': 'user', 'content': prompt}]
            )
            
            cleaned = response['message']['content'].strip()
            
            # Generate insight
            insight = self._generate_insight(cleaned)
            
            return cleaned, insight
            
        except Exception as e:
            print(f"Error in clean_text: {e}")
            # Fallback: basic cleanup
            cleaned = self._basic_cleanup(raw_text)
            return cleaned, "Note saved successfully."
    
    def _basic_cleanup(self, text: str) -> str:
        """Fallback basic cleanup if AI fails"""
        # Remove extra whitespace
        text = ' '.join(text.split())
        # Capitalize first letter
        text = text[0].upper() + text[1:] if text else text
        # Add period if missing
        if text and text[-1] not in '.!?':
            text += '.'
        return text
    
    def _generate_insight(self, text: str) -> str:
        """Generate a helpful insight about the note"""
        prompt = f"""Analyze this note and provide ONE brief insight (max 15 words).

Note: {text}

What type of note is this? What's the main topic? Be concise."""

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{'role': 'user', 'content': prompt}]
            )
            return response['message']['content'].strip()
        except:
            return "Note saved successfully."
    
    def extract_keywords(self, text: str) -> List[str]:
        """Extract 3-5 key concepts from text"""
        prompt = f"""Extract 3-5 key concepts/keywords from this text.

Text: {text}

Return ONLY the keywords separated by commas, nothing else.
Example: marketing, social media, business growth"""

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{'role': 'user', 'content': prompt}]
            )
            
            keywords_text = response['message']['content'].strip()
            # Parse keywords
            keywords = [k.strip() for k in keywords_text.split(',')]
            # Clean and limit to 5
            keywords = [k for k in keywords if k and len(k) > 2][:5]
            
            return keywords
            
        except Exception as e:
            print(f"Error extracting keywords: {e}")
            # Fallback: simple word frequency
            words = re.findall(r'\b\w{4,}\b', text.lower())
            from collections import Counter
            common = Counter(words).most_common(5)
            return [word for word, _ in common]
