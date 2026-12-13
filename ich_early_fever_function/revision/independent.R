# Independently construct the design matrix, fit models and compute HC0 variances and pooled estimates in R.
options(stringsAsFactors=FALSE,warn=1)
suppressPackageStartupMessages(library(data.table))
setDTthreads(2)
v="revision"
cache=file.path("cache",v)
out=file.path(v,"out")
readtab=function(n) as.data.frame(fread(file.path(cache,paste0(n,".csv")),na.strings=c("","NA")))
store=function(d,n) fwrite(d,file.path(out,paste0(n,".csv")))
knots3=function(x) as.numeric(quantile(x,c(.1,.5,.9)))
spline3=function(x,k) {
 u=function(a) pmax(x-a,0)^3
 (u(k[1])-(k[3]-k[1])/(k[3]-k[2])*u(k[2])+(k[2]-k[1])/(k[3]-k[2])*u(k[3]))/(k[3]-k[1])^2
}
mat=function(d,k) {
 a=data.frame(fever=d$fever,age=d$age,agecurve=spline3(d$age,k),linr=d$log_inr_first,plt=d$platelets_first,lcr=d$log_creatinine_first,lglu=d$log_glucose,monitor=d$log_n_temp)
 a[,2:8]=scale(a[,2:8])
 for (cn in grep("_cat$",names(d),value=TRUE)) {
  z=as.character(d[[cn]])
  if(length(unique(z))>1) {
   dum=model.matrix(~factor(z))[, -1,drop=FALSE]
   colnames(dum)=paste0(cn,"_",seq_len(ncol(dum)))
   a=cbind(a,dum)
  }
 }
 stopifnot(!anyNA(a))
 x=as.matrix(a)
 q=qr(cbind(1,x))
 x[,sort(q$pivot[seq_len(q$rank)][-1]-1),drop=FALSE]
}
ordinal=function(x,y){
 y=as.integer(y)+1L
 p=ncol(x);m=max(y)-1L
 stopifnot(all(tabulate(y,m+1)>0))
 dd=data.frame(x,ordinalout=ordered(y))
 f=MASS::polr(ordinalout~.,data=dd,method="logistic",control=list(maxit=1500,reltol=1e-13))
 stopifnot(f$convergence==0,length(coef(f))==p)
 b=c(coef(f),f$zeta)
 # Compute individual analytic scores for the original cutpoints and slopes. Estimate observed information by finite differences.
 score=function(u) {
   eta=drop(x%*%u[seq_len(p)])
   cuts=c(-Inf,u[p+seq_len(m)],Inf)
   high=plogis(cuts[y+1]-eta);low=plogis(cuts[y]-eta)
   prob=high-low
   dh=high*(1-high)/prob;dl=low*(1-low)/prob
   cbind(x*(low+high-1),vapply(seq_len(m),function(j) dh*(y==j)-dl*(y==j+1),numeric(length(y))))
 }
 s=score(b)
 h=-numDeriv::jacobian(function(u)colSums(score(u)),b,method="simple",method.args=list(eps=1e-6))
 iv=solve((h+t(h))/2)
 cov=crossprod(s%*%iv)
 stopifnot(all(is.finite(cov)))
 list(b=b,V=cov,ll=as.numeric(logLik(f)),grad=max(abs(colSums(s))))
}
binary=function(x,y){
 a=cbind(x,intercept=1)
 f=glm.fit(a,y,family=binomial(),control=glm.control(maxit=100,epsilon=1e-11))
 stopifnot(f$converged)
 pr=f$fitted.values
 iv=solve(crossprod(a,a*(pr*(1-pr))))
 list(b=f$coefficients,V=crossprod((a*(y-pr))%*%iv))
}
pool=function(b,u){
 M=length(b);q=mean(b);w=mean(u);between=if(M==1)0 else var(b)
 tvar=w+(1+1/M)*between
 df=if(between==0)Inf else (M-1)*(1+w/((1+1/M)*between))^2
 se=sqrt(tvar);hw=qt(.975,df)*se
 data.frame(m=M,beta=q,se=se,OR=exp(q),low=exp(q-hw),high=exp(q+hw),p=2*pt(-abs(q/se),df),within=w,between=between)
}
runcheck=function(){
 d=readtab("same")
 k=knots3(d$age[d$mi==1])
 x=list();a=list()
 for(i in 0:20){
  z=d[d$mi==i,];X=mat(z,k)
  fit=ordinal(X,z$functional_outcome)
  x[[i+1]]=data.frame(mi=i,n=nrow(z),beta=fit$b[1],se=sqrt(fit$V[1,1]),loglik=fit$ll,p_terms=ncol(X),maxscore=fit$grad)
 }
 x=do.call(rbind,x)
 py=fread(file.path(out,"python_ordinal.csv"))
 stopifnot(all(x$mi==py$mi),all(x$p_terms==py$p_terms),all(x$n==py$n))
 for(j in c("beta","se","loglik")) x[[paste0("d_",j)]]=x[[j]]-py[[j]]
 store(x,"r_by_imputation")
 a$cc=cbind(n=x$n[1],pool(x$beta[1],x$se[1]^2))
 a$main=cbind(n=x$n[2],pool(x$beta[-1],x$se[-1]^2))
 for(nm in c("same","orig_home","full_in_hospital_mortality","full_discharge_home")){
  z=if(nm=="same") d[d$mi>0,] else readtab(nm)
  y=if(grepl("home",nm))"discharge_home" else "in_hospital_mortality"
  kk=if(grepl("^full",nm))knots3(z$age[z$mi==1]) else k
  fits=lapply(split(z,z$mi),function(t) binary(mat(t,kk),t[[y]]))
  a[[nm]]=cbind(n=sum(z$mi==1),pool(sapply(fits,function(f)f$b[1]),sapply(fits,function(f)f$V[1,1])))
 }
 ans=do.call(rbind,a);ans$model=rownames(ans)
 print(ans);print(sapply(x[,8:10],function(z)max(abs(z))))
 store(ans,"r_independent")
 capture.output(sessionInfo(),packageVersion("MASS"),packageVersion("numDeriv"),file=file.path(out,"R_environment.txt"))
}
if(sys.nframe()==0)runcheck()
