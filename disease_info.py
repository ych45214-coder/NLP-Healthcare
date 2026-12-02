"""Transparent disease -> information mapping (general, educational health knowledge).

IMPORTANT
- This file is written by hand from widely published general patient-education knowledge. It is NOT learned from
  Healthcare.csv and NOT produced by the classifier. (Healthcare.csv's labels turned out to carry no usable
  symptom signal, so a dataset-derived symptom list would be meaningless - see the notebook, section 3.)
- It only lists the 30 disease names that occur in Healthcare.csv.
- No medicines or doses are recommended and nothing here claims a cure. Everything is general information and
  does not replace a clinician's advice. Please have a medical professional review it before any real-world use.
- Not everyone with a condition has every listed symptom, and the same symptoms occur in many conditions.
"""

def _d(overview, symptoms, care, precautions, see_doctor, urgent):
    return {"overview": overview, "symptoms": symptoms, "care_tips": care, "precautions": precautions,
            "see_doctor": see_doctor, "urgent": urgent}

CALL = "Seek emergency medical help immediately (call your local emergency number)"

DISEASE_INFO = {
    "Allergy": _d(
        "An allergy is an over-reaction of the immune system to a normally harmless substance such as pollen, dust mites, pets, foods or insect stings.",
        ["Sneezing", "Runny nose", "Itchy or watery eyes", "Skin rash or hives", "Itchy skin", "Cough"],
        ["Note what seems to trigger your symptoms and keep a short diary.", "Keep living spaces clean and well ventilated.", "Ask a pharmacist or doctor what is suitable for you before taking anything."],
        ["Avoid known triggers where possible.", "Check food labels carefully if you have a food allergy.", "If you have been prescribed emergency medication, keep it with you."],
        ["Symptoms last more than a couple of weeks or keep returning.", "Symptoms disturb sleep or daily life.", "You are not sure what is triggering your reaction."],
        ["Swelling of the lips, tongue or face", "Difficulty breathing or wheezing", "Feeling faint, or widespread hives after a sting or food (possible anaphylaxis)"]),
    "Anemia": _d(
        "Anemia means the blood has fewer healthy red blood cells or less haemoglobin than normal, so the body gets less oxygen. It has many possible causes, such as low iron, low vitamin B12 or blood loss.",
        ["Tiredness or fatigue", "Weakness", "Dizziness or light-headedness", "Shortness of breath on exertion", "Pale skin", "Headache"],
        ["Rest when you feel tired and stand up slowly.", "Eat a varied, balanced diet.", "Do not start supplements before a doctor has found the cause."],
        ["Avoid self-treating with iron without testing, as too much iron can be harmful.", "Report any heavy or prolonged bleeding.", "Follow up on blood tests as advised."],
        ["Ongoing tiredness or breathlessness with no clear cause.", "Heavy periods or any blood in stool or vomit.", "Pale skin together with dizziness."],
        ["Chest pain", "Fainting", "Severe shortness of breath at rest"]),
    "Anxiety": _d(
        "Anxiety disorders involve excessive worry or fear that is hard to control and interferes with daily life. They are common and treatable.",
        ["Constant worry or nervousness", "Restlessness", "Difficulty sleeping", "Racing heart", "Sweating", "Trembling", "Fatigue"],
        ["Try regular physical activity and a regular sleep routine.", "Slow, deep breathing or relaxation exercises can help some people.", "Limit caffeine and alcohol and talk to someone you trust."],
        ["Do not stop prescribed treatment without medical advice.", "Avoid relying on alcohol or other substances to cope.", "Seek support early rather than waiting for symptoms to build up."],
        ["Worry is persistent and hard to control.", "It affects work, relationships or sleep.", "You have panic attacks or physical symptoms you cannot explain."],
        ["Thoughts of harming yourself - contact local emergency services or a crisis line right away", "Chest pain that could be a heart problem", "Severe breathlessness"]),
    "Arthritis": _d(
        "Arthritis means inflammation or wear of one or more joints, causing pain and stiffness. Osteoarthritis and rheumatoid arthritis are common types.",
        ["Joint pain", "Joint stiffness, especially in the morning", "Swelling around joints", "Reduced range of movement", "Tiredness"],
        ["Gentle, regular movement and stretching as advised by a clinician or physiotherapist.", "Warm or cold packs may ease discomfort for some people.", "Maintain a healthy weight to reduce joint load."],
        ["Avoid overloading painful joints.", "Do not rely on unverified remedies; discuss pain relief options with a doctor or pharmacist.", "Use supportive footwear and aids if recommended."],
        ["Joint pain or swelling lasts more than a few days.", "Morning stiffness lasts more than 30 minutes.", "Joints become warm, red or hard to move."],
        ["A hot, red, very painful joint together with fever", "Sudden inability to use a joint", "Joint pain after a significant injury"]),
    "Asthma": _d(
        "Asthma is a long-term condition in which the airways become inflamed and narrow, causing breathing difficulty. Symptoms often come in episodes and can be triggered by allergens, exercise, smoke or infections.",
        ["Wheezing", "Shortness of breath", "Chest tightness", "Coughing, especially at night or with exercise"],
        ["Follow the asthma action plan from your doctor.", "Avoid known triggers.", "Keep prescribed reliever medication within reach.", "Monitor your symptoms."],
        ["Avoid exposure to smoke and dust where possible.", "Maintain a clean environment.", "Follow the doctor's recommended asthma management plan."],
        ["Increasing breathing difficulty.", "Symptoms that do not improve.", "Frequent asthma attacks or waking at night with symptoms."],
        ["Severe shortness of breath or difficulty speaking in full sentences", "Blue or grey lips or face", "A reliever medicine that does not help"]),
    "Bronchitis": _d(
        "Bronchitis is inflammation of the airways (bronchial tubes) that carry air to the lungs. Acute bronchitis often follows a cold or flu; chronic bronchitis is linked with long-term irritation such as smoking.",
        ["Cough, sometimes with mucus", "Sore throat", "Tiredness", "Mild fever or chills", "Chest discomfort", "Shortness of breath"],
        ["Rest and drink plenty of fluids.", "Avoid smoke and other lung irritants.", "A humid environment may ease coughing for some people."],
        ["Avoid smoking and second-hand smoke.", "Wash hands often to limit spread of infections.", "Do not take antibiotics unless a doctor prescribes them."],
        ["Cough lasts more than 3 weeks.", "Fever lasts more than a few days.", "You have repeated episodes of bronchitis."],
        ["Coughing up blood", "Severe difficulty breathing", "Chest pain or confusion"]),
    "COVID-19": _d(
        "COVID-19 is an infectious respiratory illness caused by the SARS-CoV-2 virus. It ranges from no symptoms to severe illness.",
        ["Fever", "Cough", "Sore throat", "Tiredness", "Muscle or body aches", "Headache", "Loss of taste or smell", "Shortness of breath"],
        ["Rest and drink fluids.", "Monitor your symptoms.", "Follow current local public-health guidance on testing and isolation."],
        ["Stay away from others while symptomatic, as local guidance advises.", "Wash hands and ventilate indoor spaces.", "Consider a mask around people at higher risk."],
        ["You have symptoms and belong to a higher-risk group (older age, pregnancy, long-term conditions).", "Symptoms are getting worse after several days.", "You need advice on testing or treatment options."],
        ["Difficulty breathing", "Persistent chest pain or pressure", "Confusion, or blue lips or face"]),
    "Chronic Kidney Disease": _d(
        "Chronic kidney disease (CKD) is a gradual loss of kidney function over months or years. Early stages often have no symptoms and are found by blood or urine tests.",
        ["Fatigue", "Swelling of the legs, ankles or around the eyes", "Loss of appetite", "Nausea", "Changes in urination", "Itchy skin"],
        ["Follow your doctor's guidance on diet, fluids and blood-pressure control.", "Keep regular appointments and tests.", "Stay physically active as advised."],
        ["Check with a doctor or pharmacist before taking any medicine or supplement, as some can harm the kidneys.", "Manage blood pressure and diabetes if you have them.", "Avoid smoking."],
        ["You have diabetes, high blood pressure or a family history of kidney disease and have not been checked.", "Swelling or changes in urination.", "Ongoing unexplained tiredness."],
        ["Very little or no urine", "Severe shortness of breath", "Confusion or severe drowsiness"]),
    "Common Cold": _d(
        "The common cold is a mild viral infection of the nose and throat. It usually clears up by itself within about a week to ten days.",
        ["Runny or blocked nose", "Sneezing", "Sore throat", "Cough", "Mild headache", "Mild tiredness"],
        ["Rest and drink plenty of fluids.", "Saline nasal rinses or steam may ease congestion for some people.", "Ask a pharmacist for advice before taking any over-the-counter product."],
        ["Wash hands often and cover coughs and sneezes.", "Avoid sharing cups and towels.", "Stay at home if you feel unwell to avoid spreading it."],
        ["Symptoms last more than 10 days or get worse after improving.", "High or persistent fever.", "You have long-term lung conditions or a weakened immune system."],
        ["Difficulty breathing", "Chest pain", "Severe headache with stiff neck or confusion"]),
    "Dementia": _d(
        "Dementia is a group of conditions that cause a decline in memory, thinking and everyday abilities. Alzheimer's disease is the most common type.",
        ["Memory loss that affects daily life", "Difficulty planning or solving problems", "Confusion about time or place", "Trouble finding words", "Changes in mood or behaviour"],
        ["Keep a regular routine and a safe, familiar environment.", "Stay physically and socially active as able.", "Involve family or carers in planning support."],
        ["Make the home safe (for example, reduce fall and wandering risks).", "Keep a list of medicines and appointments.", "Plan ahead for support and legal matters while the person can take part."],
        ["Memory or thinking problems are noticeable to you or to people close to you.", "Sudden changes in behaviour or confusion.", "A carer needs support."],
        ["Sudden confusion, severe drowsiness or new weakness (could be another medical emergency)", "Risk of harm to the person or others", "Wandering into unsafe situations"]),
    "Depression": _d(
        "Depression is a common but serious mood disorder that causes persistent low mood or loss of interest and affects how a person feels, thinks and functions. It is treatable.",
        ["Persistent sadness or low mood", "Loss of interest in activities", "Fatigue", "Sleep problems", "Changes in appetite or weight", "Difficulty concentrating", "Feelings of worthlessness"],
        ["Keep a regular routine, sleep pattern and some daily activity.", "Stay in contact with people you trust.", "Talk to a health professional about support options."],
        ["Avoid alcohol and recreational drugs, which can worsen mood.", "Do not stop prescribed treatment without medical advice.", "Reach out early if symptoms return."],
        ["Low mood lasts more than two weeks.", "It affects work, relationships or sleep.", "You feel hopeless or cannot cope."],
        ["Thoughts of suicide or self-harm - contact local emergency services or a crisis line right away", "Hearing or seeing things that are not there", "Being unable to look after yourself"]),
    "Dermatitis": _d(
        "Dermatitis is inflammation of the skin. Eczema (atopic dermatitis) and contact dermatitis are common types, causing itchy, red or dry skin.",
        ["Itchy skin", "Red rash", "Dry, cracked or scaly skin", "Swelling or blisters in some cases"],
        ["Moisturise regularly with a fragrance-free product.", "Keep skin clean and avoid scratching.", "Ask a pharmacist or doctor before using any cream."],
        ["Avoid known irritants and allergens.", "Use mild, fragrance-free soaps.", "Wear gloves when handling harsh chemicals."],
        ["The rash is widespread, painful or does not improve.", "Sleep is disturbed by itching.", "The skin is weeping, crusted or looks infected."],
        ["Rash with fever", "Rapidly spreading redness, pain or pus", "Swelling of the face or difficulty breathing"]),
    "Diabetes": _d(
        "Diabetes is a long-term condition in which the body cannot properly control blood sugar (glucose), either because it makes too little insulin or cannot use it effectively.",
        ["Increased thirst", "Frequent urination", "Tiredness", "Blurred vision", "Unexplained weight loss", "Slow-healing cuts"],
        ["Follow the plan agreed with your healthcare team (diet, activity, monitoring).", "Attend regular check-ups, including eye and foot checks.", "Maintain a healthy weight."],
        ["Do not change prescribed treatment without medical advice.", "Check your feet regularly for sores.", "Know the signs of very low and very high blood sugar."],
        ["You have symptoms such as strong thirst, frequent urination or unexplained weight loss.", "You have risk factors and have not been tested.", "Blood sugar readings are often out of range."],
        ["Confusion, drowsiness or fainting", "Fruity-smelling breath with vomiting and abdominal pain", "Blood sugar that is dangerously low or high"]),
    "Epilepsy": _d(
        "Epilepsy is a neurological condition in which abnormal brain activity causes repeated seizures. Seizures vary from brief lapses of awareness to convulsions.",
        ["Seizures", "Temporary confusion", "Staring spells", "Uncontrollable jerking movements", "Loss of awareness"],
        ["Take prescribed treatment exactly as directed by your doctor.", "Keep a regular sleep routine.", "Keep a diary of seizures and possible triggers."],
        ["Take safety precautions around water, heights and driving as your doctor advises.", "Make sure people close to you know basic seizure first aid.", "Avoid known triggers."],
        ["You have had a possible seizure for the first time.", "Seizures change in pattern or become more frequent.", "You have side effects from treatment."],
        ["A seizure lasting more than 5 minutes", "Repeated seizures without recovery in between", "Injury, difficulty breathing or a seizure in water"]),
    "Food Poisoning": _d(
        "Food poisoning is illness caused by eating food or drink contaminated with bacteria, viruses or toxins. It often starts within hours to days of eating.",
        ["Nausea", "Vomiting", "Diarrhea", "Abdominal pain or cramps", "Fever", "Loss of appetite", "Tiredness"],
        ["Sip fluids often to avoid dehydration.", "Rest and eat small, plain meals once you feel able.", "Ask a pharmacist or doctor before taking any medicine for symptoms."],
        ["Wash hands thoroughly after using the toilet and before handling food.", "Cook food well and store it at safe temperatures.", "Avoid preparing food for others while you are ill."],
        ["Symptoms last more than a couple of days.", "You cannot keep fluids down.", "You are pregnant, elderly, very young or have a weakened immune system."],
        ["Signs of dehydration: very dry mouth, little urine, dizziness", "Blood in vomit or stool", "High fever or severe abdominal pain"]),
    "Gastritis": _d(
        "Gastritis is inflammation of the stomach lining. It can be caused by infection, certain pain medicines, alcohol or stress on the stomach.",
        ["Upper abdominal pain or burning", "Nausea", "Vomiting", "Feeling full early", "Bloating", "Loss of appetite"],
        ["Eat smaller, more frequent meals.", "Notice which foods or drinks worsen symptoms.", "Avoid heavy meals late at night."],
        ["Limit alcohol and avoid smoking.", "Check with a doctor or pharmacist before taking anti-inflammatory pain medicines.", "Follow up if symptoms keep returning."],
        ["Symptoms last more than a week or keep coming back.", "Unintentional weight loss.", "Symptoms despite lifestyle changes."],
        ["Vomiting blood or material that looks like coffee grounds", "Black, tarry stools", "Severe, sudden abdominal pain"]),
    "Heart Disease": _d(
        "Heart disease covers conditions that affect the heart and blood vessels, such as coronary artery disease, heart failure and rhythm problems.",
        ["Chest pain, pressure or tightness", "Shortness of breath", "Swelling of the legs or ankles", "Fatigue", "Dizziness", "Irregular or racing heartbeat"],
        ["Follow your doctor's advice on diet, activity and treatment.", "Do not smoke and limit alcohol.", "Keep blood pressure and cholesterol checked."],
        ["Take prescribed treatment exactly as directed.", "Keep regular follow-up appointments.", "Know your emergency plan."],
        ["You have new or worsening breathlessness, swelling or fatigue.", "You have risk factors such as high blood pressure, diabetes or family history.", "Occasional chest discomfort with exertion."],
        ["Chest pain or pressure, especially with sweating, nausea or pain spreading to the arm or jaw", "Sudden severe shortness of breath", "Fainting"]),
    "Hypertension": _d(
        "Hypertension (high blood pressure) is a long-term condition in which pressure in the arteries stays too high. It often has no symptoms but raises the risk of heart disease and stroke.",
        ["Often no symptoms", "Headache (in severe cases)", "Dizziness", "Blurred vision", "Shortness of breath"],
        ["Have your blood pressure measured regularly.", "Limit salt, stay active and keep a healthy weight.", "Take prescribed treatment as directed."],
        ["Do not stop blood-pressure treatment without medical advice.", "Limit alcohol and avoid smoking.", "Keep follow-up appointments."],
        ["Your readings are repeatedly above the recommended range.", "You have a family history or other risk factors and have not been checked.", "You get headaches or vision changes."],
        ["Severe headache with confusion or vision problems", "Chest pain", "Weakness or numbness on one side, or difficulty speaking"]),
    "IBS": _d(
        "Irritable bowel syndrome (IBS) is a common long-term gut condition causing abdominal pain and altered bowel habits without visible damage to the bowel.",
        ["Abdominal pain or cramps", "Bloating", "Diarrhea", "Constipation", "Relief of pain after a bowel movement"],
        ["Keep a diary of foods and symptoms to spot triggers.", "Eat regular meals and manage stress.", "Discuss dietary changes with a doctor or dietitian."],
        ["Avoid known trigger foods.", "Do not ignore new or changing symptoms.", "Stay hydrated."],
        ["Symptoms are persistent or affect your quality of life.", "Your symptoms change or worsen.", "You are over 50 and symptoms are new."],
        ["Blood in stool or black stools", "Unexplained weight loss", "Severe or constant abdominal pain, or fever"]),
    "Influenza": _d(
        "Influenza (flu) is a contagious viral infection of the nose, throat and lungs. It usually comes on suddenly and can be more severe than a cold.",
        ["Fever and chills", "Cough", "Sore throat", "Muscle or body aches", "Headache", "Fatigue", "Runny nose"],
        ["Rest and drink plenty of fluids.", "Stay home while you have a fever.", "Ask a pharmacist or doctor about suitable symptom relief."],
        ["Consider an annual flu vaccination.", "Wash hands often and cover coughs.", "Avoid close contact with others while ill."],
        ["Symptoms last more than a week or worsen.", "You are in a higher-risk group (older age, pregnancy, chronic conditions).", "Fever lasts more than 3 days."],
        ["Difficulty breathing", "Chest pain or pressure", "Confusion, severe vomiting or blue lips"]),
    "Liver Disease": _d(
        "Liver disease is a broad term for conditions that damage the liver, such as hepatitis, fatty liver disease and cirrhosis. Early disease may have no symptoms.",
        ["Fatigue", "Nausea", "Loss of appetite", "Abdominal pain or swelling", "Yellowing of the skin or eyes (jaundice)", "Itchy skin", "Weight loss"],
        ["Avoid alcohol if advised.", "Eat a balanced diet and keep a healthy weight.", "Attend follow-up appointments and tests."],
        ["Check with a doctor or pharmacist before taking any medicine or supplement.", "Ask about hepatitis vaccination.", "Practise safe hygiene and avoid sharing needles or razors."],
        ["Yellowing of the skin or eyes.", "Persistent abdominal discomfort or swelling.", "Unexplained tiredness, itching or weight loss."],
        ["Vomiting blood or black stools", "Confusion or severe drowsiness", "Rapidly increasing abdominal swelling or severe pain"]),
    "Migraine": _d(
        "Migraine is a neurological condition causing recurring, often severe headaches, usually on one side of the head, sometimes with nausea and sensitivity to light and sound.",
        ["Throbbing headache", "Nausea", "Vomiting", "Sensitivity to light or sound", "Blurred vision or visual disturbances (aura)", "Dizziness"],
        ["Rest in a quiet, dark room during an attack.", "Keep a headache diary to spot triggers.", "Keep regular sleep, meals and fluids."],
        ["Avoid known triggers.", "Discuss suitable treatment and prevention with a doctor.", "Avoid overusing pain relief, which can worsen headaches."],
        ["Headaches are frequent or getting worse.", "Headaches disturb daily life.", "Your headache pattern changes."],
        ["Sudden, severe 'worst-ever' headache", "Headache with weakness, confusion, difficulty speaking or vision loss", "Headache with fever and stiff neck, or after a head injury"]),
    "Obesity": _d(
        "Obesity is a long-term condition of excess body fat that can harm health and increases the risk of diabetes, heart disease, joint problems and other conditions.",
        ["Weight gain", "Shortness of breath on exertion", "Fatigue", "Joint or back pain", "Excess sweating", "Sleep problems"],
        ["Aim for gradual, sustainable changes in eating and activity.", "Seek support from a doctor or dietitian.", "Set realistic goals and track progress."],
        ["Avoid crash diets and unverified supplements.", "Have regular health checks (blood pressure, blood sugar).", "Build activity into daily routines."],
        ["You are concerned about your weight or its effect on your health.", "You have breathlessness, joint pain or sleep problems.", "You want a personalised plan."],
        ["Chest pain", "Sudden severe shortness of breath", "Swelling or pain in one leg"]),
    "Parkinson's": _d(
        "Parkinson's disease is a progressive nervous-system condition that mainly affects movement, causing tremor, stiffness and slowness.",
        ["Tremors at rest", "Slowed movement", "Muscle stiffness", "Balance problems", "Changes in handwriting or speech"],
        ["Stay active with exercise and physiotherapy as advised.", "Follow the treatment plan from your specialist.", "Make the home safe to reduce falls."],
        ["Do not stop or change medicines without medical advice.", "Use aids and take care with stairs.", "Keep follow-up appointments."],
        ["You notice tremor, stiffness or slowness.", "Falls or balance problems occur.", "Symptoms or treatment side effects change."],
        ["A serious fall or injury", "Sudden confusion or hallucinations", "Difficulty swallowing with choking or breathing problems"]),
    "Pneumonia": _d(
        "Pneumonia is an infection that inflames the air sacs in one or both lungs. It can be mild or life-threatening, especially in older adults, young children and people with other illnesses.",
        ["Cough, sometimes with mucus", "Fever and chills", "Shortness of breath", "Chest pain when breathing or coughing", "Fatigue", "Sweating", "Loss of appetite"],
        ["Rest and drink plenty of fluids.", "Follow the treatment plan your doctor gives you.", "Avoid smoking."],
        ["Do not take antibiotics unless prescribed.", "Wash hands often.", "Ask about recommended vaccinations."],
        ["Cough with fever lasts more than a few days.", "You feel increasingly breathless.", "You are older, pregnant or have a long-term condition."],
        ["Difficulty breathing or fast breathing", "Blue lips or face", "Confusion, or chest pain that is severe"]),
    "Sinusitis": _d(
        "Sinusitis is inflammation of the sinuses, the air-filled spaces around the nose and eyes. It often follows a cold or allergy.",
        ["Blocked or runny nose", "Facial pain or pressure", "Headache", "Reduced sense of smell", "Cough", "Sore throat"],
        ["Rest and drink fluids.", "Steam inhalation or saline rinses may ease congestion for some people.", "Ask a pharmacist for advice on suitable relief."],
        ["Avoid smoke and known allergens.", "Treat allergies as advised by a doctor.", "Avoid forceful nose blowing."],
        ["Symptoms last more than 10 days or return often.", "Fever or severe facial pain.", "Symptoms improve then get worse."],
        ["Swelling or redness around the eyes", "Severe headache with stiff neck or confusion", "Changes in vision"]),
    "Stroke": _d(
        "A stroke happens when blood flow to part of the brain is blocked or a blood vessel bursts. It is a medical emergency, and fast treatment limits brain damage.",
        ["Sudden weakness or numbness, especially on one side", "Drooping of the face", "Difficulty speaking or understanding", "Sudden blurred or lost vision", "Sudden severe headache", "Dizziness or loss of balance"],
        ["Do not wait to see if symptoms pass - this is an emergency.", "After a stroke, follow your rehabilitation and treatment plan.", "Keep blood pressure and cholesterol under control."],
        ["Know the FAST signs (Face, Arms, Speech, Time).", "Manage blood pressure, diabetes and heart rhythm problems.", "Avoid smoking and limit alcohol."],
        ["You have risk factors such as high blood pressure, diabetes or irregular heartbeat.", "You had a brief episode of stroke-like symptoms that resolved (still needs urgent assessment).", "You need help with recovery."],
        [CALL + " for sudden face drooping, arm weakness, speech difficulty, or sudden loss of vision or balance", "Sudden, severe headache", "Sudden confusion"]),
    "Thyroid Disorder": _d(
        "Thyroid disorders affect the thyroid gland in the neck, which regulates metabolism. It can be underactive (hypothyroidism) or overactive (hyperthyroidism).",
        ["Fatigue", "Weight gain or weight loss", "Sensitivity to cold or heat", "Sweating", "Tremors", "Mood changes", "Swelling in the neck"],
        ["Take prescribed treatment as directed.", "Attend regular blood tests.", "Keep a regular routine for sleep and activity."],
        ["Do not stop treatment without medical advice.", "Tell your doctor about any other medicines you take.", "Report new symptoms promptly."],
        ["Unexplained changes in weight, energy or mood.", "A lump or swelling in the neck.", "Palpitations or heat or cold intolerance."],
        ["Chest pain or very fast, irregular heartbeat", "Severe confusion or drowsiness", "Difficulty breathing or swallowing"]),
    "Tuberculosis": _d(
        "Tuberculosis (TB) is a bacterial infection that mainly affects the lungs and can spread through the air. It is treatable with a full course of prescribed treatment.",
        ["Cough lasting more than 3 weeks", "Coughing up blood or mucus", "Fever", "Night sweats", "Weight loss", "Fatigue", "Loss of appetite", "Chest pain"],
        ["If TB is diagnosed, complete the full treatment exactly as prescribed.", "Rest and eat a nutritious diet.", "Follow public-health advice to protect others."],
        ["Cover your mouth when coughing and keep rooms well ventilated.", "Do not stop treatment early.", "Contacts may need screening - ask your clinic."],
        ["A cough lasting 3 weeks or more.", "Night sweats or unexplained weight loss.", "Contact with someone who has TB."],
        ["Coughing up blood", "Severe shortness of breath", "Severe chest pain"]),
    "Ulcer": _d(
        "A peptic ulcer is a sore in the lining of the stomach or the first part of the small intestine. Common causes are infection with H. pylori and long-term use of some pain medicines.",
        ["Burning abdominal pain", "Bloating", "Nausea", "Loss of appetite", "Heartburn", "Unintentional weight loss"],
        ["Eat regular, smaller meals.", "Avoid foods that clearly worsen your symptoms.", "Seek medical assessment, as treatment depends on the cause."],
        ["Avoid smoking and limit alcohol.", "Check with a doctor or pharmacist before using anti-inflammatory pain medicines.", "Complete any treatment prescribed."],
        ["Stomach pain lasts more than a week or keeps returning.", "Unintentional weight loss.", "You frequently take pain medicines and have stomach pain."],
        ["Vomiting blood or material that looks like coffee grounds", "Black, tarry stools", "Sudden, severe abdominal pain"]),
}
