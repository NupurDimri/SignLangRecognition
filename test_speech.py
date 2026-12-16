
import pyttsx3

words = ["Hello", "How are you", "Welcome to my project"]

for word in words:
    print("Speaking:", word)

    engine = pyttsx3.init("sapi5")
    engine.setProperty("rate", 150)
    engine.say(word)
    engine.runAndWait()
    engine.stop()

    del engine

print("Speech test completed!")
