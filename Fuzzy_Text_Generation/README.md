
# A possible New Way of Natural Language Processing and Text Generation using Fuzzy-logic-like Degree of Membership values of Tokens in Fuzzy-Sets


#                                                                                                                   आ नो भद्राः क्रतवो यन्तु विश्वतः
#                           "Let noble thoughts come to us from every side"




# Pre-requisites for running the python-source-files (Weight_Training.py and Text_Generation.py)
1. Python is required (version used by us 3.11.9)
2. tiktoken is required (version used by us 0.13.0)
3. numpy is required (version used by us 2.4.6)
4. Microsoft Visual Studio Code Editor 


# Running the python_source_files for weight-training and / or text-generation 
1. Download the repository and go (or extract it) to the folder "Fuzzy_Text_Generation"
2. An already pre-trained weight-file is there namely "token_and_weight_array.npy" file, 
   based on the texts/Tokens from small "Sample_Text.txt" file (English language based text).
3. If you have extracted/copiied the folder "Fuzzy_Text_Generation" in your 'D'- drive, 
   you can just open the file "Text-Generation.py" in Visual Studio Code Editor and run
   the file. It will generate texts, based on the training-weights and token-information
   already present in "token_and_weight_array.npy" file. The starting-context or 
   starting-data is the phrase -- "This is the way". You can change the phrase to your
   own choice, but at-least two-words or Tokens are required initially to generate further 
   text or else error will be thrown.
   If you don't have the folder "Fuzzy_Text_Generation" in your'D'-drive, then please change 
   the path to access the "token_and_weight_array.npy" file in Text_Generation.py accordingly,
   i.e in the line 57, weight_arr = np.load("D:/Fuzzy_Text_Generation/token_and_weight_array.npy").
   The same is true for 'Weight_Training.py' file, where if you want to train weights on your
   own, using the "Sample_Text.txt" file, please change the paths on line 4 i.e.
   file_path = "D:/Fuzzy_Text_Generation/Sample_Text.txt" and save the weights on line 132 using
   np.save("D:/Fuzzy_Text_Generation/token_and_weight_array.npy", enc_B_g_F) accordingly. 
   Saving over same file-name, will overwrite the existing file.

4. The entire theory, algorithm and code of the work is explained in much detail in the following file 
   'A possible New Way of Natural Language Processing and Text Generation using Fuzzy-logic-like Degree of Membership values of Tokens in Fuzzy-Sets.pdf'
    inside 'Fuzzy_Text_Generation' folder. A same word-file os also provided. It is better to read the .pdf file first and then consequently relate with 
    the files Weight_Training.py and Text_Generation.py one after another. 

    The text generation by the proposed-method (or its variations so far) has not been yet satisfaory. More efforts are needed and work is continuing.


Yours Faithfully
Sugata Bhattacharyya