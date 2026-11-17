"""Microbatch native exact retrieval; coalesce identical immutable queries."""
from collections import OrderedDict,defaultdict
from concurrent.futures import Future
from copy import deepcopy
from queue import Queue,Empty
from threading import Lock,Thread
import time


class BatchedRetriever:
    def __init__(self,native,batch_size=128,wait_seconds=.05,cache_size=4096,worker_init=None):
        if batch_size<1 or wait_seconds<0 or cache_size<0:
            raise ValueError('Invalid retrieval scheduling configuration')
        self.native=native
        self.topk=native.topk
        self.batch_size=batch_size
        self.wait_seconds=wait_seconds
        self.cache_size=cache_size
        self.cache=OrderedDict()
        self.pending={}
        self.lock=Lock()
        self.queue=Queue()
        self.worker_init=worker_init
        self.worker=Thread(target=self._run,name='native-retrieval-batcher',daemon=True)
        self.ready=Future()
        self.worker.start()
        self.ready.result()

    def search(self,query,num=None,return_score=False):
        key=(query,self.topk if num is None else num)
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                result=deepcopy(self.cache[key])
                return result if return_score else result[0]
            future=self.pending.get(key)
            if future is None:
                future=Future()
                self.pending[key]=future
                self.queue.put((key,future))
        result=deepcopy(future.result())
        return result if return_score else result[0]

    def _run(self):
        try:
            if self.worker_init is not None:self.worker_init()
        except Exception as error:
            self.ready.set_exception(error)
            return
        self.ready.set_result(None)
        stopping=False
        while not stopping:
            first=self.queue.get()
            if first is None:return
            batch=[first]
            deadline=time.monotonic()+self.wait_seconds
            while len(batch)<self.batch_size:
                try:item=self.queue.get(timeout=max(0,deadline-time.monotonic()))
                except Empty:break
                if item is None:
                    stopping=True
                    break
                batch.append(item)
            groups=defaultdict(list)
            for item in batch:groups[item[0][1]].append(item)
            for topk,items in groups.items():
                try:
                    started=time.monotonic()
                    docs,scores=self.native.batch_search([key[0] for key,_ in items],num=topk,return_score=True)
                    if len(docs)!=len(items) or len(scores)!=len(items):
                        raise ValueError('Native retrieval batch is misaligned')
                    results=list(zip(docs,scores))
                    print({"retrieval_batch_queries":len(items),"retrieval_seconds":round(time.monotonic()-started,3)},flush=True)
                except Exception as error:
                    with self.lock:
                        for key,future in items:
                            self.pending.pop(key,None)
                            future.set_exception(error)
                    continue
                with self.lock:
                    for (key,future),result in zip(items,results):
                        if self.cache_size:
                            self.cache[key]=deepcopy(result)
                            self.cache.move_to_end(key)
                            while len(self.cache)>self.cache_size:self.cache.popitem(last=False)
                        self.pending.pop(key,None)
                        future.set_result(result)

    def close(self):
        self.queue.put(None)
        self.worker.join(timeout=5)
        if self.worker.is_alive():raise RuntimeError('Retrieval worker is still processing requests')
