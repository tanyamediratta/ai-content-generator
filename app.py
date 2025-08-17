import sqlite3
from flask import Flask, request, jsonify, render_template
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# --- Database Setup ---
# This file will store your prompts and the AI's responses
DATABASE = 'ai_responses.db'

def get_db_connection():
    """Establishes a connection to the SQLite database."""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

# --- AI Model Setup ---
# We use a small, efficient model for this project
model_name = 'google/flan-t5-base'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# --- Flask App Setup ---
app = Flask(__name__)

# --- Routes ---

# The main route for the web page
@app.route('/')
def index():
    """Serves the main HTML page for the frontend."""
    return render_template('index.html')

# The API endpoint for generating content
@app.route('/generate', methods=['POST'])
def generate_content():
    """
    Handles POST requests to generate content based on user prompts.
    It takes a prompt and content type, uses the AI model to generate a response,
    saves the interaction to a database, and returns the result as JSON.
    """
    # 1. Get the user's prompt and content type from the request
    data = request.get_json()
    prompt = data.get('prompt', '')
    content_type = data.get('content_type', 'generic')
    
    # Prompt Engineering: Define templates for different content types
    prompt_templates = {
        'generic': 'Generate a creative response for the following: ',
        'summary': 'Based on the following article, identify the main idea and key supporting points. Write a paragraph consisting of 7-8 lines that summarizes the content. Article to summarize: ',
        'headline': 'Write a compelling and catchy headline for the following: '
    }

    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400

    # 2. Apply the correct prompt template to the user's input
    template = prompt_templates.get(content_type, prompt_templates['generic'])
    input_text = template + prompt
    
    # Print the final input to the model for debugging
    print(f"Input text sent to model: {input_text}")
    
    # 3. Encode the input text for the AI model
    input_ids = tokenizer.encode(input_text, return_tensors='pt', max_length=512, truncation=True)
    
    # 4. Generate content using the AI model with sampling for creative output
    output_ids = model.generate(
        input_ids, 
    max_length=200,          # Increased max length to allow for more text
    num_beams=5,
    do_sample=True,
    top_k=70,                # Increased from 50 to 70 to consider more words
    temperature=0.9,         # Increased from 0.7 to 0.9 for more creativity
    repetition_penalty=1.5,  # Discourage the model from repeating itself
    early_stopping=True
    )
    generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # 5. Save the prompt and response to the database
    try:
        conn = get_db_connection()
        conn.execute("INSERT INTO responses (prompt, generated_text) VALUES (?, ?)",
                     (prompt, generated_text))
        conn.commit()
    except sqlite3.OperationalError:
        print("Database table 'responses' not found. Please run the setup script.")
    finally:
        conn.close()

    # 6. Return the generated text as a JSON response
    return jsonify({"generated_text": generated_text})

# --- Main block to run the app ---
if __name__ == '__main__':
    # Set debug=True to get automatic reloading on code changes
    # and to see more detailed error messages.
    app.run(debug=True)