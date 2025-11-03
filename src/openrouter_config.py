"""
🌙 Moon Dev's OpenRouter Configuration
Built with love by Moon Dev 🚀

Unified AI client configuration using OpenRouter for all models
"""

import os
import openai
from dotenv import load_dotenv
from termcolor import cprint

# Load environment variables
load_dotenv()

class OpenRouterClient:
    """Unified OpenRouter client for all AI models"""
    
    def __init__(self):
        """Initialize OpenRouter client"""
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("🚨 OPENROUTER_API_KEY not found in environment variables!")
        
        self.client = openai.OpenAI(
            api_key=self.api_key,
            base_url="https://openrouter.ai/api/v1"
        )
        
        cprint("🚀 OpenRouter client initialized!", "green")
    
    def get_client(self):
        """Get the OpenRouter OpenAI client"""
        return self.client
    
    @staticmethod
    def get_model_mapping():
        """Get model name mapping for OpenRouter"""
        return {
            "claude-3-haiku-20240307": "anthropic/claude-3-haiku",
            "claude-3-sonnet-20240229": "anthropic/claude-3-sonnet", 
            "claude-3-opus-20240229": "anthropic/claude-3-opus",
            "claude-3-5-sonnet-20241022": "anthropic/claude-3.5-sonnet",
            "deepseek-chat": "deepseek/deepseek-chat",
            "deepseek-reasoner": "deepseek/deepseek-r1",
            "gpt-4": "openai/gpt-4",
            "gpt-4-turbo": "openai/gpt-4-turbo",
            "gpt-3.5-turbo": "openai/gpt-3.5-turbo"
        }
    
    def map_model_name(self, model_name):
        """Map model name to OpenRouter format"""
        mapping = self.get_model_mapping()
        return mapping.get(model_name, model_name)
    
    def chat_completion(self, model, messages, max_tokens=1024, temperature=0.7, **kwargs):
        """
        Create chat completion using OpenRouter
        
        Args:
            model: Model name (will be mapped to OpenRouter format)
            messages: List of message objects
            max_tokens: Maximum tokens for response
            temperature: Creativity vs precision (0-1)
            **kwargs: Additional parameters
        """
        openrouter_model = self.map_model_name(model)
        
        try:
            response = self.client.chat.completions.create(
                model=openrouter_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            cprint(f"❌ OpenRouter API error: {e}", "red")
            raise

# Global OpenRouter client instance
_openrouter_client = None

def get_openrouter_client():
    """Get global OpenRouter client instance"""
    global _openrouter_client
    if _openrouter_client is None:
        _openrouter_client = OpenRouterClient()
    return _openrouter_client