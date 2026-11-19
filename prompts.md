plan.md
 create this application with testing its end-to-end working

Add option to configure multiple AI providers even considering local models via ollama. it should also accepts inputs like my resume and keep that in mind or in application's context so that it can help anyone to crack interviews based on user's past career history

Create Readme file and setup guide document for this application. Also make sure it should analyse ongoing media(analyse audio playing in speaker or any connected device) and then answer based on audio(call/video)

Rename to "Budie" instead of "OpenParakeet"

unable to load pdf or docx file into application, it got hangged

also make it to read particular application window to analyse ongoing test(interview questionaire) and give answers. Most of time these types of tests do have multiple choice answers or single answer from multiple options or to provide breif on particular topic.

Some of platform do detect switching between application, which interupts the interview or online test assessment. This application should be always displayed overlay and should not be tracked by any other application even on screen sharing.

Make this application run easily(without any command), User can install and double click on application to run and interact with it.

Its detecting audio which is good. but not able to understand the context .i.e. transcribe clearly shows that interviewer asked question and application also showed the question in text but did not given an answer at all. had to wait even after wait there is no answer from AI. Add free AI providers like OpenRouter, OpenCode etc.

There should be option to toggle the features(like click on Analyse call should activate and deactivate analysing of call or audio and same for other buttons). Also application is not detection question correctly if i'm giving an online test

Make the application's dialog box resizable.

Not able to disable Click-Thru

There should be option to minimize/maximize the application dialog box. Also it should not be always on top. Some times i need to work on other application so it should allow me to access those applications. Not able to resize the dialog box

Is it possible that application took screenshot of target window selected in settings and then send AI to analyse question and revert with correct answer only. Also if there are multiple choice answers then select correct answer in that.

Resizing application dialog box is not working. Add minimize and maximize button on left size of close button. Resizing should be same as other application windows gets resize.

Question extraction and Answer is not correct.
add option to choose below AI API endpoint
PRIMARY_MODEL_BASE_URL=[https://princess-guacamole-siding.ngrok-free.dev/v1](https://princess-guacamole-siding.ngrok-free.dev/v1)
PRIMARY_MODEL_NAME=Ornith-1.5-35B-A3B

I have placed documentation for ServiceNow. Mostly i wanted to use this application for ServiceNow interview, exams only. Can you add intelligence layer for AI to search from added documentation first and if not found look for online.

Remove ServiceNow docs search(rag bot) feature from application.

When i try to turn of stealth mode application get crashed.

when application window is smaller in size(resized manually)) action buttons should be converted into icon based instead of text based.i.e. responsive design. Application is targetting the active windows instead of manually configured window in settings of application itself

tessaract is installed as window application in local machine. Also add option to use below model
from openai import OpenAI

client = OpenAI(
  base_url = "<https://integrate.api.nvidia.com/v1>",
  api_key = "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"
)

completion = client.chat.completions.create(
  model="nvidia/nemotron-3-super-120b-a12b",
  messages=[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"Which number is larger, 9.11 or 9.8?"}],
  temperature=0.5,
  top_p=1,
  max_tokens=1024,
  stream=False
)

print(completion.choices[0].message)
