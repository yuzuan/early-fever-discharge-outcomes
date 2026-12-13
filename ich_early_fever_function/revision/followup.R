# Compare monitoring adjustments in a fixed sample and check sparse dual diagnoses in one motor stratum.
source("revision/independent.R")
d=readtab("same")
ims=split(d[d$mi>0,],d$mi[d$mi>0])
h=readtab("extra")
k=knots3(ims[[1]]$age)
f=ims[[1]]$fever
y=ims[[1]]$functional_outcome
res=list()
go=function(n,ix,ex=f,noCount=FALSE,inter=FALSE){
 fs=lapply(ims,function(z){
  z=z[ix,];z$fever=ex[ix]*1
  X=mat(z,k)
  if(noCount) X=X[,colnames(X)!="monitor",drop=FALSE]
  if(inter)X=cbind(z$fever*(h$motor[ix]=="4-5"),z$fever*(h$motor[ix]=="1-3"),X)
  ordinal(X,y[ix])
 })
 if(inter){
  a=sapply(fs,function(o)o$b[1:2])
  U=Reduce("+",lapply(fs,function(o)o$V[1:2,1:2]))/20+1.05*cov(t(a))
  stat=as.numeric(t(rowMeans(a))%*%solve(U,rowMeans(a)))
  return(store(data.frame(n=sum(ix),stat=stat,df=2,p=pchisq(stat,2,lower.tail=FALSE)),"motor_interaction"))
 }
 o=pool(sapply(fs,function(v)v$b[1]),sapply(fs,function(v)v$V[1,1]))
 res[[n]]<<-cbind(model=n,n=sum(ix),exposed=sum(ex[ix]),o,maxscore=max(sapply(fs,function(o)o$grad)),maxcoeff=max(sapply(fs,function(o)max(abs(o$b)))))
 store(do.call(rbind,res),"monitor_motor")
}
for(g in c("6","4-5","1-3"))go(paste0("pure_motor_",g),h$motor==g & !h$both)
go("motor_interaction",h$motor!="missing" & !h$both,inter=TRUE)
go("all_no_count",!is.na(f),f,TRUE)
go("coverage_no_count",h$adequate,f,TRUE)
go("coverage_sampled_no_count",h$adequate,h$sampled,TRUE)
go("eight_no_count",h$blocks==8,f,TRUE)
go("eight_sampled_no_count",h$blocks==8,h$sampled,TRUE)
go("not_adequate",!h$adequate & h$motor!="missing" & !h$both)
