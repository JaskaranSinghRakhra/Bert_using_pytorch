import torch
import torch.nn as nn
from cnn_bert import Model
from dataset import Data
from bertsdata import mlm_tokens
from pathlib import Path
from torch.utils.data import TensorDataset,DataLoader
# data
if Path('data.pt').is_file():
    data=torch.load('data.pt')
else:
    data=Data()
    docs=data.get_docs()
    lines=data.split_lines()
    attention,tokens,sentiments,labels,vocab_size=data.get_tokens()

    mlm=mlm_tokens(tokens,attention)
    mlm_toks,mlm_labels=mlm.apply()

    dic={
        'mlm_tokens':mlm_toks,
        'mlm_labels':mlm_labels,
        'attention':attention,
        'sentiments':sentiments,
        'labels':labels,
        'real_tokens':tokens,
        'vocab_size':vocab_size
    }

    torch.save(
        dic,
        'data.pt'
    )
    data=torch.load('data.pt')
# loss
mlm_loss=nn.CrossEntropyLoss(ignore_index=-100)
nsp_loss=nn.CrossEntropyLoss()
# device
device='cuda' if torch.cuda.is_available() else 'cpu'
# model
model=Model(vocab_size=data['vocab_size'],num_dim=728,embedd=128,tokens=128,hidden=16,num_block=8,drop=0.2).to(device)

# optimizer
optimizer=torch.optim.Adam(model.parameters(),lr=5e-5)
test=int(len(data['mlm_tokens'])*0.1)
train_dataset=TensorDataset(
    data['mlm_tokens'][test:],
    data['sentiments'][test:],
    data['mlm_labels'][test:],
    data['labels'][test:],
    data['attention'][test:]
)

test_dataset=TensorDataset(
    data['mlm_tokens'][:test],
    data['sentiments'][:test],
    data['mlm_labels'][:test],
    data['labels'][:test],
    data['attention'][:test]
)

train_data=DataLoader(train_dataset,32,shuffle=True)
test_data=DataLoader(test_dataset,32,True)
best_loss=float('inf')
# training loop
epochs=10
for i in range(epochs):
    model.train()
    train_loss=0
    for idx,(toks,sens,labs,nsp_labs,atts) in enumerate(train_data):
        toks=toks.to(device)
        sens=sens.to(device)
        labs=labs.to(device)
        nsp_labs=nsp_labs.to(device)
        atts=atts.to(device)
        words,nsp=model(toks,sens,atts)
        word_loss=mlm_loss(words.view(-1,data['vocab_size']),labs.view(-1))
        other_loss=nsp_loss(nsp,nsp_labs)
        total_loss=word_loss+other_loss
        train_loss=train_loss+total_loss.item()
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        if(idx%100==0):
            print(f'loss at epoch:{i} step:{idx} loss:{total_loss.item()}')
    train_loss=train_loss/len(train_data)
    model.eval()
    with torch.inference_mode():
        test_loss=0
        for idx,(toks,sens,labs,nsp_labs,atts) in enumerate(test_data):
            toks=toks.to(device)
            sens=sens.to(device)
            labs=labs.to(device)
            nsp_labs=nsp_labs.to(device)
            atts=atts.to(device)
            words,nsp=model(toks,sens,atts)
            word_loss=mlm_loss(words.view(-1,data['vocab_size']),labs.view(-1))
            other_loss=nsp_loss(nsp,nsp_labs)
            total=word_loss+other_loss
            test_loss=test_loss+total.item()
        test_loss=test_loss/len(test_data)
        if test_loss<best_loss:
            best_loss=test_loss
            torch.save(
                {
                    'epochs':i+1,
                    'model_state_dict':model.state_dict(),
                    'best_loss':best_loss,
                    'optimizer_state_dict':optimizer.state_dict()
                },
                'Base_model.pt'
            )
            print(f'Best model saved at loss: {best_loss}')
        print(f'For epoch:{i} \nTrain-loss: {train_loss} \nTest-loss: {test_loss}')

print('Done :)')

        