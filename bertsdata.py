import random
import torch
from dataset import Data

class mlm_tokens():
    def __init__(self,tokens,attention):
        self.tokens=tokens.clone()
        self.data=tokens.clone()
        self.attention=attention.clone()
    def masks(self,atten,tokes):
        count=(atten==1).sum()
        total=int(0.15*count)
        indx=random.sample(range(count),total)
        data1=tokes.clone()
        data2=torch.full_like(tokes,-100)
        for i in indx:
            if(data1[i]!=101 and data1[i]!=102 and data1[i]!=103):
                data2[i]=data1[i]
                data1[i]=103
            else:
                x=random.randint(0,count-1)
                while(data1[x]==101 and data2[x]==102 and data1[x]==103):
                    x=random.randint(0,count-1)
                data2[x]=data1[x]
                data1[x]=103
        return data1,data2
    def apply(self):
        mlm_toks=[]
        mlm_labels=[]
        size=self.tokens[0].shape
        for i in range(len(self.tokens)):
            a,b=self.masks(self.attention[i],self.tokens[i])
            mlm_toks.append(a)
            mlm_labels.append(b)
        mlm_toks=torch.stack(mlm_toks)
        mlm_labels=torch.stack(mlm_labels)
        return mlm_toks,mlm_labels

