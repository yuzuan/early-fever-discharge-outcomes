source("revision/independent.R")
d=readtab("same")
ims=split(d[d$mi>0,],d$mi[d$mi>0])
h=readtab("extra")
k=knots3(ims[[1]]$age)
K=as.vector(quantile(h$tmax,c(.05,.35,.65,.95)))
basis=function(x) {
 tp=function(j)pmax(x-K[j],0)^3
 rcs=function(j)(tp(j)-(K[4]-K[j])/(K[4]-K[3])*tp(3)+(K[3]-K[j])/(K[4]-K[3])*tp(4))/(K[4]-K[1])^2
 cbind(temp=x-37,s1=rcs(1),s2=rcs(2))
}
run=function(x,nm){
 fits=lapply(ims,function(z){
  x0=mat(z,k)
  ordinal(cbind(basis(x),x0[,-1]),z$functional_outcome)
 })
 b=sapply(fits,function(f)f$b[1:3])
 V=Reduce("+",lapply(fits,function(f)f$V[1:3,1:3]))/length(fits)
 Q=rowMeans(b)
 B=cov(t(b))
 tot=V+(1+1/ncol(b))*B
 test=function(ix) {
  stat=as.numeric(t(Q[ix])%*%solve(tot[ix,ix],Q[ix]))
  pchisq(stat,length(ix),lower.tail=FALSE)
 }
 res=data.frame(variable=nm,k1=K[1],k2=K[2],k3=K[3],k4=K[4],overall=test(1:3),nonlinear=test(2:3),maxscore=max(sapply(fits, function(f)f$grad)))
 grid=seq(35.5,40.5,.025)
 a=sweep(basis(grid),2,basis(37)[1,],"-")
 l=a%*%Q
 hw=1.959964*sqrt(pmax(0,rowSums(a*(a%*%tot))))
 store(data.frame(x=grid,OR=drop(exp(l)),lo=drop(exp(l-hw)),hi=drop(exp(l+hw))),paste0("curve_",nm))
 print(res)
 res
}
store(rbind(run(h$tmax,"raw"),run(h$tmax_w,"clipped")),"spline")
br=seq(32,43,.25)
store(data.frame(left=head(br,-1),n=hist(h$tmax,br,right=FALSE,plot=FALSE)$counts),"temp_hist")
