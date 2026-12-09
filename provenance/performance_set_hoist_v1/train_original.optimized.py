def train_original(cfg,bundle,model,remove_ids,seed,epochs=None,train_override=None):
    set_seed(seed);device=cfg['device'];u=cfg['unlearning']
    model.to(device);data=bundle.data.clone().to(device)
    if train_override is None:
        removal_lookup=set(remove_ids)
        retained=[i for i in bundle.train_indices if bundle.rows[i]['record_id'] not in removal_lookup]
    else:retained=list(train_override)
    if not retained:raise ValueError('All training records removed; task undefined for this training protocol')
    pos=bundle.record_edges[:,retained].to(device);mp=torch.cat([pos,pos.flip(0)],1)
    pool=negative_pool(bundle,max(len(retained),u['evaluation_negatives']),cfg['seed']+305).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=u['lr'],weight_decay=u['weight_decay'])
    losses=[]
    for epoch in range(epochs or u['original_epochs']):
        model.train();optimizer.zero_grad(set_to_none=True)
        z=model(data.x,mp)
        choice=torch.randint(pool.shape[1],(len(retained),),device=device);neg=pool[:,choice]
        logits=model.decode(z,pos,neg);labels=torch.cat([torch.ones(pos.shape[1],device=device),torch.zeros(neg.shape[1],device=device)])
        loss=F.binary_cross_entropy_with_logits(logits,labels)
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite original/retraining loss')
        loss.backward();optimizer.step();losses.append(float(loss.detach()))
    model.eval();return model,losses
