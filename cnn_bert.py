import torch 
import torch.nn as nn
from transformers import BertTokenizer

# lets write model
class embedding(nn.Module):
    def __init__(self,vocab_size,num_dim):
        super().__init__()
        self.embedd=nn.Embedding(vocab_size,num_dim)
    def forward(self,X):
        return self.embedd(X)

class conv(nn.Module):
    def __init__(self,in_embed,out_embed,kernel_size,stride,padding):
        super().__init__()
        self.con=nn.Conv1d(in_channels=in_embed,out_channels=out_embed,kernel_size=kernel_size,stride=stride,padding=padding)
    def forward(self,X):
        out=self.con(X)
        return out

class cnn(nn.Module):
    def __init__(self,in_embedds,out_embedds):
        super().__init__()
        self.seq=nn.Sequential(
            conv(in_embed=in_embedds,out_embed=512,kernel_size=3,padding=1,stride=1),
            conv(in_embed=512,out_embed=256,kernel_size=3,padding=1,stride=1),
            conv(in_embed=256,out_embed=out_embedds,kernel_size=3,padding=1,stride=1)
        )
    def forward(self,X):
        x=X.transpose(-1,-2)
        out=self.seq(x)
        out=out.transpose(-1,-2)
        return out
    
class positional(nn.Module):
    def __init__(self,tokens,out_embedd):
        super().__init__()
        self.pos=nn.Embedding(tokens,out_embedd)
    def forward(self,X):
        out=self.pos(X)
        return out

class semantic(nn.Module):
    def __init__(self,out_embedd):
        super().__init__()
        self.sem=nn.Embedding(2,out_embedd)
    def forward(self,X):
        out=self.sem(X)
        return out

class attention(nn.Module):
    def __init__(self,embedds,hidden):
        super().__init__()
        self.key=nn.Linear(in_features=embedds,out_features=hidden,bias=False)
        self.query=nn.Linear(in_features=embedds,out_features=hidden,bias=False)
        self.values=nn.Linear(in_features=embedds,out_features=hidden,bias=False)
    def forward(self,X,mask=None):
        k=self.key(X)
        q=self.query(X)
        out=q@k.transpose(-1,-2)
        out =out/(k.shape[-1] ** 0.5)
        if mask is not None:
            out=out.masked_fill(mask==0,float('-inf'))
        out1=torch.softmax(out,dim=-1)
        v=self.values(X)
        out=out1@v
        return out

class multi(nn.Module):
    def __init__(self,embedds,hidden,num_head,drop):
        super().__init__()
        self.mode=nn.ModuleList([attention(embedds=embedds,hidden=hidden) for i in range(num_head)])
        self.proj=nn.Linear(embedds,embedds)
        self.drop=nn.Dropout(drop)
    def forward(self,X,mask=None):
        out=torch.cat([i(X,mask) for i in self.mode],dim=-1)
        out=self.proj(out)
        out=self.drop(out)
        return out

class feed(nn.Module):
    def __init__(self,embedd):
        super().__init__()
        self.lin1=nn.Linear(embedd,embedd*4)
        self.lin2=nn.Linear(embedd*4,embedd)
        self.act=nn.GELU()
    def forward(self,X):
        out=self.lin1(X)
        out=self.act(out)
        return self.lin2(out)

class block(nn.Module):
    def __init__(self,embedds,hidden,drop):
        super().__init__()
        num_head=embedds//hidden
        self.mode=multi(embedds=embedds,num_head=num_head,drop=drop,hidden=hidden)
        self.layer1=nn.LayerNorm(embedds)
        self.layer2=nn.LayerNorm(embedds)
        self.ffn=feed(embedd=embedds)
        self.drop=nn.Dropout(drop)
    def forward(self,x,mask=None):
        x = x +self.drop(self.mode(self.layer1(x), mask))
        x = x +self.drop(self.ffn(self.layer2(x)))
        return x

class Model(nn.Module):
    def __init__(self,vocab_size,num_dim,embedd,tokens,hidden,num_block,drop):
        super().__init__()
        self.emb=embedding(vocab_size=vocab_size,num_dim=num_dim)
        self.cnn=cnn(in_embedds=num_dim,out_embedds=embedd)
        self.posi=positional(tokens=tokens,out_embedd=embedd)
        self.sem=semantic(embedd)
        self.blocks=nn.ModuleList([block(embedds=embedd,hidden=hidden,drop=drop) for i in range(num_block)])
        self.word=nn.Linear(embedd,vocab_size)
        self.nsp=nn.Linear(embedd,2)
    def forward(self,X,semantic,mask=None):
        b,t=X.shape
        embs=self.emb(X)
        sems=self.sem(semantic)
        pos=self.posi(torch.arange(t,device=X.device))
        out=pos+sems
        out=self.cnn(embs)+out
        if mask is not None:
            mask=mask.unsqueeze(1)
        for i in self.blocks:
            out=i(out,mask)
        words=self.word(out)
        x=out[:,0,:]
        pre=self.nsp(x)
        return words,pre 
       