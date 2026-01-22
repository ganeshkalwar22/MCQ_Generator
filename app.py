from flask import Flask,render_template,redirect,request
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pypdf import PdfReader
import os
import json
from dotenv import load_dotenv


parser=StrOutputParser()



load_dotenv()

app=Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

llm=HuggingFaceEndpoint(repo_id="meta-llama/Llama-3.3-70B-Instruct",max_new_tokens=512)
model=ChatHuggingFace(llm=llm)

with open("temp.json", "r", encoding="utf-8") as f:
    RESPONSE_JSON = json.dumps(json.load(f), indent=2)

def extract_text_from_pdf(pdf_path):
    pdf_reader = PdfReader(pdf_path)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    
    return text

def invoke_model(context, num_mcqs, subject, tone):
    Template1="""
    Text:{text}
    You are an expert MCQ maker. Given the above {text}, it is your job to \
    create a quiz  of {number} multiple choice questions for {subject} students in {tone} tone. 
    Make sure the questions are not repeated and check all the questions to be conforming the text as well.
    Make sure to format your response like  RESPONSE_JSON below  and use it as a guide. \
    Ensure to make {number} MCQs
    ### RESPONSE_JSON
    {response_json}
    """
    prompt1=PromptTemplate(
    template=Template1,
    input_variables=["text","number","subject","tone","response_json"])
    chain = prompt1 | model | parser
    result = chain.invoke({
        "text": context,         
        "number": num_mcqs,       
        "subject": subject,
        "tone": tone,
        "response_json": RESPONSE_JSON
    })
  

    return result


@app.route("/",methods=(["GET","POST"]))
def main():
    output=None
    mcqs=None
    if request.method=="POST":
        pdf_file = request.files.get("pdf_file")
        num_mcqs = request.form.get("num_mcqs")
        subject = request.form.get("subject")
        tone = request.form.get("tone")
        if pdf_file:
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], pdf_file.filename)
            pdf_file.save(file_path)

            extracted_text = extract_text_from_pdf(file_path)

            output = invoke_model(
                context=extracted_text,
                num_mcqs=num_mcqs,
                subject=subject,
                tone=tone
            )
                    
            try:
                mcqs = json.loads(output)
            except json.JSONDecodeError:
                mcqs = None 

    return render_template(
        "base.html",
        mcqs=mcqs,          
        output=output  
    )
        






if __name__=="__main__":
    app.run(debug=True)