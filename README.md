Generative AI Engineer Task - Text Generation with LSTM

1. Dataset Used:
Tiny Shakespeare (Public Domain)
Link: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

2. Generated Text Output:
Seed 1: 'o romeo'
Generated: o romeo the people than i have be content to be not

Seed 2: 'to be or not'
Generated: to be or not thought to be commanded i have not so go to

3. Bonus / Experimentation:
For this task, I experimented with the architecture by adding a Dropout layer (0.2) to prevent overfitting and tweaking the LSTM units (150 and 100). The model successfully trained over 50 epochs, reducing the categorical crossentropy loss to 4.09, resulting in coherent word generation.