import random 
import torch
import re
from nltk.tokenize import sent_tokenize
from transformers import BertTokenizer
from datasets import load_dataset
tokenizer=BertTokenizer.from_pretrained(
'bert-base-uncased'
)
import nltk
nltk.download('punkt_tab')
nltk.download('punkt')
class Data():
    def __init__(self):
        self.ds=load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        self.docs=[]
        self.curr=[]
        self.lines=[]
        self.labels=[]
        self.attention=[]
        self.tokens=[]
        self.sentiments=[]
    def get_docs(self):
        for i in self.ds['train']['text']:
            i=i.strip()
            if not i :
                continue
            if re.match(r"^=+ .* =+$",i):
                if self.curr:
                    self.docs.append(self.curr)
                    self.curr=[]
            else:
                self.curr.append(i)
        if self.curr:
            self.docs.append(self.curr)
        return self.docs
    def split_lines(self):
        for a in self.docs:
            sen=[]
            for i in a:
                sen.extend(sent_tokenize(i))
            self.lines.append(sen)
    
    def get_tokens(self):
        for idx,document in enumerate(self.lines):
            if(len(document)<2):
                continue
            for i in range(len(document)-1):
                prob=random.random()
                if(prob<0.5):
                    line1=document[i]
                    line2=document[i+1]
                    self.labels.append(1)
                else:
                    line1=document[i]
                    index=random.randint(0,len(self.lines)-1)
                    while(index==idx and len(self.lines[index])==0):
                        index=random.randint(0,len(self.lines)-1)
                    line2=random.choice(self.lines[index])
                    self.labels.append(0)
                toks=tokenizer(
                    line1,
                    line2,
                    max_length=128,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt'
                )
                self.tokens.append(toks['input_ids'].squeeze())
                self.attention.append(toks['attention_mask'].squeeze())
                self.sentiments.append(toks['token_type_ids'].squeeze())
        self.tokens=torch.stack(self.tokens)
        self.attention=torch.stack(self.attention)
        self.sentiments=torch.stack(self.sentiments)
        self.labels=torch.tensor(self.labels)
        return self.attention,self.tokens,self.sentiments,self.labels,tokenizer.vocab_size
