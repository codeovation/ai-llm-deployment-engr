import gradio as gr
from openai import OpenAI

# 1. Connect to Ollama (Look at the Base URL!)
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama" # Not used, but required
)

# 2. The Logic Function
def predict(message, history):
    # Send message to Ollama
    response = client.chat.completions.create(
        model="llama3", # Make sure you have this pulled!
        messages=[{"role": "user", "content": message}],
        stream=True
    )
    
    # Stream the answer back
    partial_message = ""
    for chunk in response:
        if chunk.choices[0].delta.content:
            partial_message += chunk.choices[0].delta.content
            yield partial_message

# 3. The Chat UI (Pre-built by Gradio!)
demo = gr.ChatInterface(predict)

# 4. Launch
demo.launch(share=True)


# import gradio as gr

# # 1. The Logic
# def echo_function(text):
#     return "You said: " + text

# # 2. The UI
# demo = gr.Interface(
#     fn=echo_function, 
#     inputs="text", 
#     outputs="text"
# )

# # 3. Launch it
# demo.launch()