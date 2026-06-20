from sqlalchemy import create_engine,column,Integer,String,Boolean
Database_URL='sqlite:///Demo.db'
engine=create_engine(Database_URL,echo=True)
