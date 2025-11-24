import ollama
from typing import Tuple

class Categorizer:
    def __init__(self, model_name: str = "llama3.1:latest"):
        self.model_name = model_name
        
        self.category_map = {
            'work': {'theme': 'blue', 'icon': '💼'},
            'personal': {'theme': 'purple', 'icon': '🏠'},
            'ideas': {'theme': 'yellow', 'icon': '💡'},
            'learning': {'theme': 'green', 'icon': '📚'},
            'meeting': {'theme': 'blue', 'icon': '📅'},
            'task': {'theme': 'orange', 'icon': '✅'},
            'other': {'theme': 'gray', 'icon': '📝'}
        }
    
    def categorize(self, text: str) -> Tuple[str, str, str, str]:
        """
        Categorize note
        Returns: (category, subcategory, theme, icon)
        """
        prompt = f"""Categorize this note into ONE of these categories:
- Work (business, meetings, projects)
- Personal (life, family, home)
- Ideas (brainstorming, creative thoughts)
- Learning (study, code, tutorials)
- Meeting (meeting notes, discussions)
- Task (todos, action items)
- Other (anything else)

Also suggest a subcategory (1-2 words).

Note: {text}

Respond in this exact format:
Category: [category]
Subcategory: [subcategory]

Example:
Category: Work
Subcategory: Marketing Strategy"""

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{'role': 'user', 'content': prompt}]
            )
            
            content = response['message']['content'].strip()
            
            # Parse response
            category = 'Other'
            subcategory = ''
            
            for line in content.split('\n'):
                if 'Category:' in line:
                    category = line.split(':', 1)[1].strip().title()
                elif 'Subcategory:' in line:
                    subcategory = line.split(':', 1)[1].strip()
            
            # Get theme and icon
            category_lower = category.lower()
            style = self.category_map.get(category_lower, self.category_map['other'])
            
            return category, subcategory, style['theme'], style['icon']
            
        except Exception as e:
            print(f"Error in categorize: {e}")
            # Fallback
            return 'Other', '', 'gray', '📝'
    
    def generate_visual_data(self, text: str, keywords: list) -> dict:
        """Generate concept map data"""
        if not keywords:
            return {'nodes': [], 'edges': []}
        
        # Create a simple hierarchical structure
        nodes = [
            {'id': 'main', 'label': 'Main Topic', 'type': 'main'}
        ]
        
        edges = []
        
        for i, keyword in enumerate(keywords):
            node_id = f'node_{i}'
            nodes.append({
                'id': node_id,
                'label': keyword.title(),
                'type': 'concept'
            })
            edges.append({
                'from': 'main',
                'to': node_id
            })
        
        return {'nodes': nodes, 'edges': edges}
